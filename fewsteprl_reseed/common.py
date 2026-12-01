from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
FEWSTEP_ROOT = ROOT / "fewsteprl-sd35-main"
RESEED_IMAGE = ROOT / "ReSeed" / "image"
for path in (FEWSTEP_ROOT, RESEED_IMAGE / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"config must be a mapping: {path}")
    return data


def required(config: dict[str, Any], *names: str) -> None:
    missing = [name for name in names if not str(config.get(name, "")).strip()]
    if missing:
        raise ValueError(f"missing config values: {', '.join(missing)}")


def read_prompts(path: str | Path, limit: int = 0) -> list[str]:
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    prompts = [item for item in prompts if item]
    return prompts[:limit] if limit > 0 else prompts


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def build_inference_config(config: dict[str, Any]):
    from fewsteprl.inference import InferenceConfig

    return InferenceConfig(
        pretrained_path=str(config["pretrained_path"]),
        dtype=str(config.get("dtype", "bf16")),
        image_resolution=int(config.get("image_resolution", 1024)),
        num_stages=3,
        stage1_lora_path=str(config["stage1_lora_path"]),
        stage2_lora_path=str(config["stage2_lora_path"]),
        stage3_lora_path=str(config["stage3_lora_path"]),
        flowmap_gate_value=float(config.get("flowmap_gate_value", 0.25)),
        flowmap_deltatime_type=str(config.get("flowmap_deltatime_type", "r")),
        num_steps=int(config.get("num_steps", 4)),
        text_max_sequence_length=int(config.get("text_max_sequence_length", 128)),
        batch_size=int(config.get("batch_size", 1)),
        distributed=False,
    )

