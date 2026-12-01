#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

from common import build_inference_config, json_dump, load_config, read_prompts, required


def save_checkpoint(adapter, optimizer, output: Path, step: int, metadata: dict) -> Path:
    import torch

    target = output / f"checkpoint-{step}"
    temporary = output / f".checkpoint-{step}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    torch.save(
        {
            "adapter_type": "sd3-block-residual-bias-v1",
            "blocks": list(adapter.block_indices),
            "image_widths": adapter.image_widths,
            "context_widths": adapter.context_widths,
            "state_dict": adapter.state_dict(),
            "step": step,
            "interval_index": 0,
            "adapter_scope": "FewStepRL FlowMap interval 0 only",
        },
        temporary / "residual_biases.pt",
    )
    torch.save({"step": step, "optimizer": optimizer.state_dict()}, temporary / "trainer_state.pt")
    json_dump(temporary / "manifest.json", {**metadata, "step": step, **adapter.statistics()})
    temporary.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit ReSeed bias to a frozen FewStepRL Stage-3 student")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int, help="override config for smoke tests")
    args = parser.parse_args()
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to train the ReSeed adapter") from exc
    cfg = load_config(args.config)
    required(cfg, "pretrained_path", "stage1_lora_path", "stage2_lora_path", "stage3_lora_path", "prompt_file")
    if int(cfg.get("num_steps", 4)) != 4:
        raise ValueError("this experiment requires the matched four-step protocol")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    from diffusers import SD3Transformer2DModel
    from fewsteprl.inference import MeanFlowNFTInference
    from fewsteprl.models.sd35_flowmap import predict_velocity_sd35_flowmap
    from reseed.diffusion.flow_matching import (
        flow_interval_secant_velocity,
        solve_teacher_flow_interval,
    )
    from reseed.models.sd3_residual_bias import SD3BlockResidualBias
    from reseed.models.sd3 import SD3Conditioning, predict_sd3_velocity

    seed = int(cfg.get("train_seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    runner = MeanFlowNFTInference(build_inference_config(cfg)).setup()
    assert runner.transformer is not None and runner.flowmap_scheduler is not None
    device = runner.device
    dtype = runner.model_dtype
    student = runner.transformer
    student.requires_grad_(False).eval()

    teacher = SD3Transformer2DModel.from_pretrained(
        str(cfg["pretrained_path"]), subfolder="transformer", torch_dtype=dtype
    ).to(device).eval().requires_grad_(False)
    blocks = list(range(int(cfg.get("block_start", 0)), int(cfg.get("block_end", 23)) + 1))
    adapter = SD3BlockResidualBias(student, blocks).to(device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=float(cfg.get("learning_rate", 1e-3)), weight_decay=0.0
    )
    prompts = read_prompts(cfg["prompt_file"])
    if not prompts:
        raise ValueError("prompt file is empty")
    batch_size = int(cfg.get("batch_size", 1))
    max_steps = args.max_steps or int(cfg.get("max_steps", 2000))
    output = Path(str(cfg.get("output_root", "outputs/fewsteprl_reseed"))) / "adapter"
    output.mkdir(parents=True, exist_ok=True)

    runner.flowmap_scheduler.set_timesteps(4, device=device)
    timestep_units = runner.flowmap_scheduler.timesteps
    boundaries = timestep_units.to(dtype=dtype) / float(runner.flowmap_scheduler.config.num_train_timesteps)
    shift = float(runner.flowmap_scheduler.config.shift)
    sigma, next_sigma = boundaries[0], boundaries[1]
    metadata = {
        "method": "reseed-on-fewsteprl-flowmap-v1",
        "student": {key: cfg[key] for key in ("stage1_lora_path", "stage2_lora_path", "stage3_lora_path")},
        "teacher": cfg["pretrained_path"],
        "student_steps": 4,
        "student_boundaries": [float(x) for x in boundaries.cpu()],
        "flowmap_gate_value": cfg.get("flowmap_gate_value", 0.25),
        "flowmap_deltatime_type": cfg.get("flowmap_deltatime_type", "r"),
        "adapter_scope": "interval 0 only",
        "blocks": blocks,
        "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
    }
    json_dump(output / "training_manifest.json", metadata)
    metrics = (output / "metrics.jsonl").open("a", encoding="utf-8", buffering=1)
    generator = torch.Generator(device=device).manual_seed(seed + 104729)
    started = time.monotonic()

    try:
        for step in range(1, max_steps + 1):
            batch_prompts = [prompts[(step * batch_size + i) % len(prompts)] for i in range(batch_size)]
            cond, pooled = runner._encode_prompts(batch_prompts)
            uncond, uncond_pooled = runner._encode_prompts([""] * batch_size)
            conditioning = SD3Conditioning(cond, pooled, uncond, uncond_pooled)
            noise = torch.randn(
                (batch_size, runner.latent_channels, runner.latent_size, runner.latent_size),
                generator=generator, device=device, dtype=dtype,
            )

            def teacher_velocity(state, sigma_batch):
                with runner._autocast():
                    return predict_sd3_velocity(
                        teacher, state, sigma_batch, conditioning,
                        guidance_scale=float(cfg.get("teacher_guidance_scale", 4.5)),
                        num_train_timesteps=int(runner.flowmap_scheduler.config.num_train_timesteps),
                        cfg_control=float(cfg.get("teacher_cfg_threshold", 0.96)),
                    )

            adapter.disable()
            with torch.no_grad():
                teacher_endpoint = solve_teacher_flow_interval(
                    teacher_velocity, noise, boundaries=boundaries, interval_index=0,
                    micro_steps=int(cfg.get("teacher_micro_steps", 7)), shift=shift,
                )
                target = flow_interval_secant_velocity(
                    noise.float(), teacher_endpoint.float(), sigma=sigma, next_sigma=next_sigma
                )
            adapter.enable()
            optimizer.zero_grad(set_to_none=True)
            t = timestep_units[0].expand(batch_size).float()
            r = timestep_units[1].expand(batch_size).float()
            with runner._autocast():
                predicted = predict_velocity_sd35_flowmap(student, noise, cond, t, pooled, r, 1.0)
            loss = F.mse_loss(predicted.float(), target)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            row = {"step": step, "loss": float(loss.detach()), "grad_norm": float(grad_norm), "wall_seconds": time.monotonic() - started}
            if step == 1 or step % int(cfg.get("log_every", 10)) == 0:
                metrics.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
            if step % int(cfg.get("save_every", 250)) == 0 or step == max_steps:
                checkpoint = save_checkpoint(adapter, optimizer, output, step, metadata)
                print(f"saved {checkpoint}", flush=True)
    finally:
        metrics.close()
        adapter.close()
        runner.close(synchronize=False)


if __name__ == "__main__":
    main()
