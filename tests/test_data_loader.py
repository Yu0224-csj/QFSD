import pickle
from pathlib import Path

import numpy as np

from qfsd.data.mmsa_pickle import MMSAPickleDataset


def test_mmsa_pickle_loader(tmp_path: Path):
    split = {
        "text": np.random.randn(4, 5, 6).astype(np.float32),
        "audio": np.random.randn(4, 7, 3).astype(np.float32),
        "vision": np.random.randn(4, 8, 4).astype(np.float32),
        "regression_labels": np.array([[1.0], [-1.0], [0.0], [0.5]], dtype=np.float32),
        "id": ["a", "b", "c", "d"],
    }
    payload = {"train": split, "valid": split, "test": split}
    path = tmp_path / "features.pkl"
    with path.open("wb") as handle:
        pickle.dump(payload, handle)
    dataset = MMSAPickleDataset(path, "train")
    assert len(dataset) == 4
    assert dataset.feature_dims() == {"L": 6, "A": 3, "V": 4}
    sample = dataset[0]
    assert sample["text_mask"].shape[0] == 5
    assert sample["audio_mask"].shape[0] == 7
    assert sample["vision_mask"].shape[0] == 8
