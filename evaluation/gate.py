import argparse
import json
import math

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def valid_score(score):

    return (
        type(score) in (int, float)
        and math.isfinite(score)
        and 0 <= score <= 1
    )


def check_gate(report, profile_name, baseline=None):

    profiles = json.loads(
        (ROOT / "evaluation" / "thresholds.json")
        .read_text(encoding="utf-8")
    )

    profile = profiles[profile_name]

    failures = []

    if report.get("mode") != profile_name:
        failures.append("Incorrect evaluation mode")

    if profile_name == "live" and not report.get("judges_run"):

        failures.append("Live judge evaluation missing")

    cases = report.get("cases", [])

    if (
        len(cases) < profile["min_cases"]
        or len(cases) != report.get("case_count")
    ):
        failures.append("Incomplete evaluation dataset")

    metrics = report.get("metrics", {})

    for metric, threshold in profile["minimum"].items():

        score = metrics.get(metric)

        if not valid_score(score):

            failures.append(
                f"{metric}: missing or invalid"
            )

        elif score < threshold:

            failures.append(
                f"{metric}: {score:.3f} below {threshold:.3f}"
            )

    if baseline is not None:

        same_dataset = (
            report["dataset_hash"]
            == baseline["dataset_hash"]
        )

        same_corpus = (
            report["corpus_hash"]
            == baseline["corpus_hash"]
        )

        same_mode = (
            report["mode"] == baseline["mode"]
            and report["judges_run"] == baseline["judges_run"]
        )

        same_measurement = (
            report["config"]["top_k"]
            == baseline["config"]["top_k"]
            and report["config"]["judge_model"]
            == baseline["config"]["judge_model"]
        )

        if not all([
            same_dataset,
            same_corpus,
            same_mode,
            same_measurement
        ]):

            failures.append(
                "Baseline is not comparable"
            )

        else:

            for metric in profile["minimum"]:

                old = baseline["metrics"].get(metric)
                new = metrics.get(metric)

                if not valid_score(old) or not valid_score(new):

                    failures.append(
                        f"Invalid regression metric: {metric}"
                    )

                    continue

                if old - new > 0.05 + 1e-9:

                    failures.append(
                        f"Regression: {metric} "
                        f"fell from {old:.3f} to {new:.3f}"
                    )

    return failures


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("report")

    parser.add_argument(
        "--profile",
        choices=["local", "live"],
        required=True
    )

    parser.add_argument("--baseline")

    args = parser.parse_args()

    report = json.loads(
        Path(args.report).read_text(
            encoding="utf-8"
        )
    )

    baseline = (
        json.loads(
            Path(args.baseline).read_text(
                encoding="utf-8"
            )
        )
        if args.baseline
        else None
    )

    failures = check_gate(
        report,
        args.profile,
        baseline
    )

    for failure in failures:
        print("FAIL:", failure)

    if failures:

        print("QUALITY GATE FAILED")

        raise SystemExit(1)

    print("QUALITY GATE PASSED")

    raise SystemExit(0)