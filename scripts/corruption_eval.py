#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from qfsd.data import build_dataloaders
from qfsd.data.corruption import corrupt_audio_snr, corrupt_text_mask, corrupt_visual_mask
from qfsd.evaluation.metrics import regression_metrics
from qfsd.models import QFSDModel
from qfsd.training.checkpoint import load_checkpoint
from qfsd.types import MultimodalBatch
from qfsd.utils import resolve_device


def evaluate_corruption(model, loader, device, modality: str, level: float):
    preds, labels, trusts = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, leave=False):
            assert isinstance(batch, MultimodalBatch)
            batch = batch.to(device)
            if modality == "audio":
                batch = corrupt_audio_snr(batch, level)
                trust_key = "A"
            elif modality == "vision":
                batch = corrupt_visual_mask(batch, level)
                trust_key = "V"
            elif modality == "text":
                batch = corrupt_text_mask(batch, level)
                trust_key = "L"
            else:
                raise ValueError(modality)
            output = model(batch, calibration_active=True)
            preds.append(output.prediction.cpu())
            labels.append(batch.labels.cpu())
            trusts.append(output.trust[trust_key].cpu())
    pred = torch.cat(preds).numpy()
    true = torch.cat(labels).numpy()
    q = torch.cat(trusts).numpy()
    metrics = regression_metrics(pred, true)
    return metrics, float(q.mean()), float(q.std())


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation-only QFSD corruption test")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="corruption_results.csv")
    parser.add_argument("--audio-snr", nargs="*", type=float, default=[30, 20, 10, 0, -10])
    parser.add_argument("--vision-mask", nargs="*", type=float, default=[0.0, 0.2, 0.4, 0.6, 0.8])
    parser.add_argument("--text-mask", nargs="*", type=float, default=[0.0, 0.2, 0.4, 0.6, 0.8])
    args = parser.parse_args()

    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    if args.data_path:
        config["data"]["path"] = args.data_path
    loaders, metadata = build_dataloaders(config)
    model = QFSDModel(config, checkpoint.get("feature_dims", metadata["feature_dims"])).to(device)
    model.load_state_dict(checkpoint["model"])

    rows = []
    for modality, levels in (
        ("audio", args.audio_snr),
        ("vision", args.vision_mask),
        ("text", args.text_mask),
    ):
        for level in levels:
            metrics, trust_mean, trust_std = evaluate_corruption(
                model, loaders["test"], device, modality, float(level)
            )
            rows.append(
                {
                    "modality": modality,
                    "level": level,
                    "MAE": metrics["MAE"],
                    "Acc7": metrics.get("Acc7"),
                    "Acc2": metrics["Acc2_posneg"],
                    "F1": metrics["F1_posneg"],
                    "trust_mean": trust_mean,
                    "trust_std": trust_std,
                }
            )
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(args.output)


if __name__ == "__main__":
    main()
