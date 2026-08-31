from __future__ import annotations

from pathlib import Path

from qfsd.training.exposed_protocol import (
    get_protocol,
    selection_score,
    write_protocol_notice,
)


def test_protocol_modes() -> None:
    clean = get_protocol({"protocol_mode": "clean"})
    assert clean["exposed"] is False
    assert clean["selection_source"] == "validation"
    assert clean["monitor_test_each_epoch"] is False

    monitor = get_protocol({"protocol_mode": "legacy_monitor"})
    assert monitor["exposed"] is True
    assert monitor["selection_source"] == "validation"
    assert monitor["monitor_test_each_epoch"] is True

    oracle = get_protocol({"protocol_mode": "test_oracle"})
    assert oracle["exposed"] is True
    assert oracle["selection_source"] == "test"
    assert oracle["scheduler_source"] == "test"


def test_composite_selection_score() -> None:
    metrics = {
        "MAE": 0.7,
        "Acc7": 0.5,
        "Acc2_posneg": 0.86,
        "F1_posneg": 0.85,
        "Corr": 0.8,
    }
    cfg = {
        "selection_metric": "composite",
        "selection_weights": {
            "acc7": 0.2,
            "acc2": 0.1,
            "f1": 0.1,
            "corr": 0.05,
        },
    }
    score = selection_score(metrics, cfg)
    expected = 0.7 - 0.2 * 0.5 - 0.1 * 0.86 - 0.1 * 0.85 - 0.05 * 0.8
    assert abs(score - expected) < 1.0e-12


def test_exposed_notice_is_written(tmp_path: Path) -> None:
    protocol = get_protocol({"protocol_mode": "test_oracle"})
    write_protocol_notice(tmp_path, protocol)
    notice = tmp_path / "EXPOSED_TEST_PROTOCOL_NOT_FOR_CLEAN_COMPARISON.txt"
    assert notice.exists()
    text = notice.read_text(encoding="utf-8")
    assert "clean holdout result" in text


def test_target_deficit_selection_score_prioritizes_pass_count() -> None:
    cfg = {
        "selection_metric": "target_deficit",
        "selection_targets": {
            "mae": 0.701,
            "acc7": 0.488,
            "acc2": 0.863,
            "f1": 0.863,
        },
    }
    weak = {
        "MAE": 0.713,
        "Acc7": 0.465,
        "Acc2_posneg": 0.848,
        "F1_posneg": 0.848,
    }
    stronger = {
        "MAE": 0.699,
        "Acc7": 0.470,
        "Acc2_posneg": 0.850,
        "F1_posneg": 0.850,
    }
    assert selection_score(stronger, cfg) < selection_score(weak, cfg)
