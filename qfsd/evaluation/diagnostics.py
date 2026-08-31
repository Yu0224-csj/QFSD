from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from qfsd.types import MultimodalBatch


def collect_outputs(model, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    storage: dict[str, list[np.ndarray]] = defaultdict(list)
    ids: list[object] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="collect", leave=False):
            assert isinstance(batch, MultimodalBatch)
            batch = batch.to(device)
            output = model(batch, calibration_active=True)
            storage["prediction"].append(output.prediction.cpu().numpy())
            storage["label"].append(batch.labels.cpu().numpy())
            storage["factor_weights"].append(output.factor_weights.cpu().numpy())
            storage["mbsa_weights"].append(output.mbsa_weights.cpu().numpy())
            for modality, value in output.trust.items():
                storage[f"trust_{modality}"].append(value.cpu().numpy())
            if output.expert_weights is not None:
                storage["expert_weights"].append(output.expert_weights.cpu().numpy())
                for name, value in output.expert_predictions.items():
                    storage[f"expert_prediction_{name}"].append(value.cpu().numpy())
                for name, value in output.attractor_gates.items():
                    storage[f"attractor_gate_{name}"].append(value.cpu().numpy())
            for name, value in output.pooled_factors.items():
                storage[f"factor_{name}"].append(value.cpu().numpy())
            ids.extend(batch.ids)
    result = {key: np.concatenate(value, axis=0) for key, value in storage.items()}
    result["ids"] = np.asarray(ids, dtype=object)
    result["factor_names"] = np.asarray(output.factor_names, dtype=object)
    if output.expert_weights is not None:
        from qfsd.models.lfhe import EXPERT_NAMES

        result["expert_names"] = np.asarray(EXPERT_NAMES, dtype=object)
    return result
