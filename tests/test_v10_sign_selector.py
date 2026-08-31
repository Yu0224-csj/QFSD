from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "v10_hard_case_sign_selector.py"
SPEC = importlib.util.spec_from_file_location("v10_hard_case_sign_selector", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_selective_sign_flip_preserves_zero_rounding_class() -> None:
    base = np.asarray([-0.42, 0.31, 0.72, -0.81], dtype=np.float64)
    probability = np.asarray([0.95, 0.05, 0.99, 0.01], dtype=np.float64)
    corrected, positive, negative = MODULE._apply_selective_sign_correction(
        base,
        probability,
        band=0.49,
        negative_threshold=0.10,
        positive_threshold=0.90,
        epsilon=1.0e-4,
    )
    assert positive.tolist() == [True, False, False, False]
    assert negative.tolist() == [False, True, False, False]
    assert np.array_equal(np.rint(base[:2]), np.rint(corrected[:2]))
    assert corrected[0] > 0.0
    assert corrected[1] < 0.0
    assert corrected[2] == base[2]
    assert corrected[3] == base[3]


def test_target_pass_count_is_strict() -> None:
    passing = {
        "MAE": 0.7009,
        "Acc7": 0.4881,
        "Acc2_posneg": 0.8631,
        "F1_posneg": 0.8631,
    }
    assert MODULE._pass_count(passing) == 4
    boundary = {
        "MAE": 0.701,
        "Acc7": 0.488,
        "Acc2_posneg": 0.863,
        "F1_posneg": 0.863,
    }
    assert MODULE._pass_count(boundary) == 0
