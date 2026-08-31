from __future__ import annotations

import numpy as np
import torch

from qfsd.data.group_cv import extract_group_id
from qfsd.training.tsd_engine import _average_state_dicts


def test_extract_group_id_mmsa_patterns() -> None:
    assert extract_group_id("03bSnISJMiM[12]") == "03bSnISJMiM"
    assert extract_group_id("video_name_7") == "video_name"
    assert extract_group_id(("speaker_video", 3)) == "speaker_video"


def test_average_state_dicts() -> None:
    first = {
        "weight": torch.tensor([1.0, 3.0]),
        "counter": torch.tensor(2, dtype=torch.long),
    }
    second = {
        "weight": torch.tensor([3.0, 5.0]),
        "counter": torch.tensor(9, dtype=torch.long),
    }
    averaged = _average_state_dicts([first, second])
    assert torch.allclose(averaged["weight"], torch.tensor([2.0, 4.0]))
    assert int(averaged["counter"]) == 2
    assert np.isfinite(averaged["weight"].numpy()).all()
