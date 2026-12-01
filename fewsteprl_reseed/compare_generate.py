#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw

from common import build_inference_config, json_dump, load_config, read_prompts, required


def contact_sheet(paths: list[Path], labels: list[str], output: Path) -> None:
    images = [Image.open(path).convert("RGB") for path in paths]
    width, height = images[0].size
    sheet = Image.new("RGB", (width * len(images), height + 32), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (image, label) in enumerate(zip(images, labels)):
        sheet.paste(image, (index * width, 32))
        draw.text((index * width + 4, 8), label, fill="black")
    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched-seed FewStepRL baseline vs ReSeed")
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args()
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for paired generation") from exc
    cfg = load_config(args.config)
    required(cfg, "pretrained_path", "stage1_lora_path", "stage2_lora_path", "stage3_lora_path", "prompt_file")
    if int(cfg.get("num_steps", 4)) != 4:
        raise ValueError("comparison requires four student steps")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    from fewsteprl.inference import MeanFlowNFTInference
    from fewsteprl.models.sd35_flowmap import predict_velocity_sd35_flowmap
    from fewsteprl.utils.image import decode_latents_to_tensor
    from reseed.models.sd3_residual_bias import load_sd3_residual_bias_adapter

    runner = MeanFlowNFTInference(build_inference_config(cfg)).setup()
    assert runner.transformer is not None and runner.flowmap_scheduler is not None
    adapter, payload = load_sd3_residual_bias_adapter(runner.transformer, args.adapter)
    adapter.to(runner.device)
    output = Path(str(cfg.get("output_root", "outputs/fewsteprl_reseed"))) / "compare"
    for variant in ("baseline", "reseed"):
        (output / variant).mkdir(parents=True, exist_ok=True)
    prompts = read_prompts(cfg["prompt_file"], int(cfg.get("max_prompts", 4)))
    seeds = [int(seed) for seed in cfg.get("seeds", [0, 1, 2, 3])]
    records = []
    runner.flowmap_scheduler.set_timesteps(4, device=runner.device)
    timesteps = runner.flowmap_scheduler.timesteps
    started = time.monotonic()

    @torch.no_grad()
    def generate(prompt: str, seed: int, use_reseed: bool):
        cond, pooled = runner._encode_prompts([prompt])
        generator = torch.Generator(device=runner.device).manual_seed(seed)
        latents = torch.randn(
            (1, runner.latent_channels, runner.latent_size, runner.latent_size),
            generator=generator, device=runner.device, dtype=runner.model_dtype,
        )
        for index in range(4):
            if use_reseed and index == 0:
                adapter.enable()
            else:
                adapter.disable()
            t = timesteps[index].expand(1).float()
            r = timesteps[index + 1].expand(1).float()
            with runner._autocast():
                velocity = predict_velocity_sd35_flowmap(
                    runner.transformer, latents, cond, t, pooled, r, 1.0
                )
            latents = runner.flowmap_scheduler.step(velocity, latents, t, r)
        tensor = decode_latents_to_tensor(runner.vae, latents)
        return runner._tensor_to_pil(tensor)[0]

    try:
        for prompt_id, prompt in enumerate(prompts):
            gallery_paths, gallery_labels = [], []
            for sample_id, seed in enumerate(seeds):
                for variant, enabled in (("baseline", False), ("reseed", True)):
                    image = generate(prompt, seed, enabled)
                    filename = f"p{prompt_id:04d}_s{sample_id:03d}_seed{seed}.png"
                    path = output / variant / filename
                    image.save(path)
                    records.append({
                        "prompt_id": prompt_id, "prompt": prompt, "sample_id": sample_id,
                        "seed": seed, "variant": variant, "image_path": str(path.resolve()),
                        "steps": 4, "reseed_interval": 0 if enabled else None,
                    })
                    gallery_paths.append(path)
                    gallery_labels.append(f"{variant} seed={seed}")
            contact_sheet(gallery_paths, gallery_labels, output / f"prompt_{prompt_id:04d}_grid.jpg")
        with (output / "manifest.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        json_dump(output / "run_metadata.json", {
            "protocol": "matched-prompt-matched-seed baseline vs first-interval ReSeed",
            "config": cfg,
            "adapter": str(Path(args.adapter).resolve()),
            "adapter_payload_step": payload.get("step"),
            "prompt_hash": hashlib.sha256("\n".join(prompts).encode()).hexdigest(),
            "num_prompts": len(prompts), "seeds": seeds,
            "elapsed_seconds": time.monotonic() - started,
        })
    finally:
        adapter.close()
        runner.close(synchronize=False)
    print(f"saved {output / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
