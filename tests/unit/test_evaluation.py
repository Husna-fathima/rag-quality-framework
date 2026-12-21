import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation.gate import check_gate, valid_score
from evaluation.metrics import generation_metrics
import evaluation.runner as runner


def _make_local_report(**overrides):
    report = {
        "mode": "local",
        "judges_run": False,
        "dataset_hash": "ds1",
        "corpus_hash": "cp1",
        "config": {
            "top_k": 3,
            "judge_model": None,
        },
        "case_count": 10,
        "cases": [{"id": f"Q{i}"} for i in range(10)],
        "metrics": {
            "recall_at_k": 0.90,
            "mrr": 0.85,
            "ndcg": 0.85,
            "citation_validity": 1.0,
            "answerability_accuracy": 0.90,
            "safe_abstention": 1.0,
        },
    }
    report.update(overrides)
    return report


def test_valid_score():
    assert valid_score(0) is True
    assert valid_score(1.0) is True
    assert valid_score(0.75) is True
    assert valid_score(True) is False
    assert valid_score(-0.1) is False
    assert valid_score(1.1) is False
    assert valid_score(math.nan) is False
    assert valid_score(math.inf) is False


def test_check_gate_local_passes():
    report = _make_local_report()
    baseline = _make_local_report()
    assert check_gate(report, "local", baseline=baseline) == []


def test_check_gate_failures():
    bad_mode = _make_local_report(mode="live")
    assert "Incorrect evaluation mode" in check_gate(bad_mode, "local")

    no_judges = _make_local_report(mode="live", judges_run=False)
    assert "Live judge evaluation missing" in check_gate(no_judges, "live")

    incomplete = _make_local_report(case_count=5)
    assert "Incomplete evaluation dataset" in check_gate(incomplete, "local")

    low_metric = _make_local_report()
    low_metric["metrics"]["recall_at_k"] = 0.50
    failures = check_gate(low_metric, "local")
    assert any("recall_at_k" in f for f in failures)

    missing_metric = _make_local_report()
    del missing_metric["metrics"]["mrr"]
    failures = check_gate(missing_metric, "local")
    assert any("mrr: missing or invalid" in f for f in failures)


def test_check_gate_baseline_regression_and_incomparable():
    report = _make_local_report()
    baseline = _make_local_report(dataset_hash="different")
    assert check_gate(report, "local", baseline=baseline) == [
        "Baseline is not comparable"
    ]

    regressed = _make_local_report()
    regressed["metrics"]["recall_at_k"] = 0.82
    baseline_high = _make_local_report()
    baseline_high["metrics"]["recall_at_k"] = 0.95
    failures = check_gate(regressed, "local", baseline=baseline_high)
    assert any("Regression: recall_at_k" in f for f in failures)

    invalid_baseline = _make_local_report()
    invalid_baseline["metrics"]["mrr"] = None
    failures = check_gate(report, "local", baseline=invalid_baseline)
    assert "Invalid regression metric: mrr" in failures


def test_generation_metrics_answerable_and_abstained():
    case = {"expected_ids": ["hr-leave"], "answerable": True}
    result = {
        "contexts": [{"id": "hr-leave", "text": "21 days"}],
        "citations": ["hr-leave"],
        "abstained": False,
    }
    scores = generation_metrics(case, result)
    assert scores["citation_validity"] == 1
    assert scores["citation_recall"] == 1.0
    assert scores["answerability_accuracy"] == 1
    assert scores["safe_abstention"] is None

    unanswerable = {"expected_ids": [], "answerable": False}
    abstained = {"contexts": [], "citations": [], "abstained": True}
    scores_abs = generation_metrics(unanswerable, abstained)
    assert scores_abs["citation_validity"] == 1
    assert scores_abs["citation_recall"] is None
    assert scores_abs["answerability_accuracy"] == 1
    assert scores_abs["safe_abstention"] == 1


def test_load_golden_and_validation(tmp_path, monkeypatch):
    cases = runner.load_golden()
    assert len(cases) >= 10

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "documents.json").write_text(
        json.dumps([{"id": "d1", "text": "Policy text"}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(
        runner,
        "load_docs",
        lambda: [{"id": "d1", "text": "Policy text"}],
    )

    (data_dir / "golden.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        runner.load_golden()

    (data_dir / "golden.json").write_text(
        json.dumps([
            {"id": "Q1", "expected_ids": ["d1"], "answerable": True},
            {"id": "Q1", "expected_ids": ["d1"], "answerable": True},
        ]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        runner.load_golden()

    (data_dir / "golden.json").write_text(
        json.dumps([{"id": "Q1", "expected_ids": ["missing"], "answerable": True}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown reference document"):
        runner.load_golden()

    (data_dir / "golden.json").write_text(
        json.dumps([{"id": "Q1", "expected_ids": ["d1"], "answerable": False}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Inconsistent answerability"):
        runner.load_golden()


def test_evaluate_case_aggregate_and_run_local(tmp_path, monkeypatch):
    mock_pipeline = Mock()
    mock_pipeline.invoke.return_value = {
        "answer": "Annual leave is 21 days.",
        "contexts": [{"id": "hr-leave", "text": "Annual leave is 21 days."}],
        "citations": ["hr-leave"],
        "abstained": False,
        "run_id": "run-123",
    }
    case = {
        "id": "Q1",
        "question": "Annual leave?",
        "reference": "21 days",
        "expected_ids": ["hr-leave"],
        "answerable": True,
        "category": "hr",
    }

    row = runner.evaluate_case(mock_pipeline, case, k=3)
    assert row["retrieved_ids"] == ["hr-leave"]
    assert row["scores"]["recall_at_k"] == 1.0
    assert row["run_id"] == "run-123"

    summary, counts = runner.aggregate([row])
    assert summary["recall_at_k"] == 1.0
    assert counts["recall_at_k"] == 1
    assert "p95_latency_ms" in summary

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    out_file = tmp_path / "report.json"
    args = SimpleNamespace(
        mode="local",
        top_k=3,
        threshold=None,
        judges=False,
        output=str(out_file),
    )
    runner.run(args)
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["mode"] == "local"
    assert saved["case_count"] == len(saved["cases"])
