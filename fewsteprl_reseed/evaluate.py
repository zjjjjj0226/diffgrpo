#!/usr/bin/env python3
from __future__ import annotations

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image


def mean_pairwise(values, distance) -> float:
    import torch

    pairs = list(itertools.combinations(values, 2))
    if not pairs:
        return float("nan")
    return float(torch.stack([distance(a, b) for a, b in pairs]).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Within-prompt LPIPS/DINO diversity")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dino-model", default="facebook/dinov2-base")
    args = parser.parse_args()
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for diversity evaluation") from exc
    records = [json.loads(line) for line in Path(args.manifest).read_text(encoding="utf-8").splitlines() if line]
    groups = defaultdict(list)
    for record in records:
        groups[(record["prompt_id"], record["variant"])].append(record)

    try:
        import lpips
    except ImportError as exc:
        raise RuntimeError("install lpips before evaluation") from exc
    from transformers import AutoImageProcessor, AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    processor = AutoImageProcessor.from_pretrained(args.dino_model)
    dino = AutoModel.from_pretrained(args.dino_model).to(device).eval()
    rows = []
    with torch.no_grad():
        for (prompt_id, variant), group in sorted(groups.items()):
            pil = [Image.open(item["image_path"]).convert("RGB") for item in group]
            lpips_inputs = [
                torch.from_numpy(__import__("numpy").array(image)).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(device)
                for image in pil
            ]
            dino_inputs = processor(images=pil, return_tensors="pt").to(device)
            features = dino(**dino_inputs).last_hidden_state[:, 0]
            features = torch.nn.functional.normalize(features.float(), dim=-1)
            rows.append({
                "prompt_id": prompt_id,
                "prompt": group[0]["prompt"],
                "variant": variant,
                "group_size": len(group),
                "lpips_mean_pairwise": mean_pairwise(lpips_inputs, lambda a, b: lpips_model(a, b).mean()),
                "dino_cosine_distance_mean_pairwise": mean_pairwise(list(features), lambda a, b: 1 - torch.dot(a, b)),
            })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
