#### Compare saved held-out probabilities for the two three-day onset windows.
#### Verify the outcome windows, fold assignments and shared participant draws. Score
#### both complete cohorts and the day keys they share, and save paired intervals.

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onset_prediction import protocol
from onset_prediction.freezing import check_results_destination, read_json, verify_hashes
from onset_prediction.metrics import INPUT_SETS, METRICS, interval_record, probability_metrics, validate_paired
from onset_prediction.workflow import write_json
from preprocessing import file_sha256


RESULTS = protocol.ROOT.parent / "results"
FAMILIES = {"logistic_regression": "logistic", "random_forest": "forest"}
PAIR_FILES = ("participant_folds.csv", "validation_fold_assignments.csv", "bootstrap_participants.csv")


def load_window(root, family, first_day, inputs):
    #### Check saved output and freeze hashes before reading evaluation data.
    frozen, evaluation = root / "frozen", root / "evaluation"
    verify_hashes(read_json(frozen / "freeze_manifest.json")["files"], frozen)
    reference = read_json(evaluation / "frozen_protocol_reference.json")
    if reference["manifest_sha256"] != file_sha256(frozen / "freeze_manifest.json"):
        raise ValueError("Evaluation and frozen input manifest do not agree")
    manifest = read_json(evaluation / "output_manifest.json")["files"]
    names = ("test_predictions.csv", "bootstrap_metrics.csv")
    verify_hashes({name: manifest[name] for name in names}, evaluation)
    status = read_json(evaluation / "run_status.json")
    settings = read_json(frozen / "evaluation_protocol.json")
    if (status["status"] != "complete" or status["model_family"] != family
            or settings["horizon_days"] != protocol.horizon_days(first_day)):
        raise ValueError("Unexpected model family, outcome window or evaluation status")

    observations = pd.read_csv(frozen / "observations.csv")
    predictions, bootstrap = (pd.read_csv(evaluation / name) for name in names)
    validate_paired(predictions, observations, pd.read_csv(frozen / PAIR_FILES[0]), family)
    draws = pd.read_csv(frozen / PAIR_FILES[2])
    if not draws.replicate.equals(bootstrap.replicate):
        raise ValueError("Bootstrap metrics do not match the saved participant draws")
    paths = [evaluation / name for name in (*names, "output_manifest.json", "frozen_protocol_reference.json")]
    paths += [frozen / "freeze_manifest.json"]
    inputs.update({str(path.resolve()): file_sha256(path) for path in paths})
    return predictions, bootstrap, [file_sha256(frozen / name) for name in PAIR_FILES]


def compare_metrics(original, revised, original_draws, revised_draws, family):
    #### Compare full-cohort scores with paired intervals and common-day scores as a check.
    before = original.set_index(["input_set", *protocol.KEY], verify_integrity=True).sort_index()
    after = revised.set_index(["input_set", *protocol.KEY], verify_integrity=True).sort_index()
    common = before.index.intersection(after.index)
    if not original_draws.replicate.equals(revised_draws.replicate):
        raise ValueError("Bootstrap replicate order differs between windows")
    rows, counts = [], []
    for scope, left, right in (("all_eligible_days", before, after),
                               ("same_day_keys", before.loc[common], after.loc[common])):
        for name in INPUT_SETS:
            old, new = probability_metrics(left.loc[name]), probability_metrics(right.loc[name])
            for metric in METRICS:
                row = {"model_family": family, "input_set": name, "cohort": scope, "metric": metric,
                       "original": old[metric], "including_today": new[metric], "difference": new[metric] - old[metric]}
                if scope == "all_eligible_days":
                    column = f"{name}_{metric}"
                    row.update(interval_record(revised_draws[column] - original_draws[column]))
                rows.append(row)
            if name == "wearable":
                for window, values in (("original", old), ("including_today", new)):
                    counts.append({"model_family": family, "cohort": scope, "window": window,
                                   **{key: values[key] for key in ("days", "positive_days", "prevalence")}})
    return pd.DataFrame(rows), pd.DataFrame(counts)


def write_comparison_report(output, metrics, counts):
    #### Show cohort changes and the primary precision comparison in a short report.
    lines = ["# Three-day luteal phase onset windows", "",
             "The original window covers tomorrow through day three. The revised window covers today through day two.",
             "Both use the same 14:00 inputs and participant assignments. The daily label can include an onset before 14:00.", "",
             "| Scored days | Original days (positive) | Including today days (positive) |",
             "| --- | ---: | ---: |"]
    cohort = counts.loc[counts.model_family.eq("logistic_regression")].set_index(["cohort", "window"])
    for key, label in (("all_eligible_days", "All eligible"), ("same_day_keys", "Shared day keys")):
        old, new = cohort.loc[(key, "original")], cohort.loc[(key, "including_today")]
        lines.append(f"| {label} | {old.days:,.0f} ({old.positive_days:.0f}) | {new.days:,.0f} ({new.positive_days:.0f}) |")

    lines += ["", "| Model | Inputs | Original AP | Including today AP | Change [95% CI] |",
              "| --- | --- | ---: | ---: | ---: |"]
    full = metrics.loc[metrics.cohort.eq("all_eligible_days") & metrics.metric.eq("average_precision")]
    for row in full.itertuples(index=False):
        label = row.model_family.replace("_", " ").capitalize()
        lines.append(f"| {label} | {row.input_set} | {row.original:.3f} | {row.including_today:.3f} | "
                     f"{row.difference:+.3f} [{row.ci_lower:+.3f}, {row.ci_upper:+.3f}] |")
    lines += ["", "Each window uses its own outcomes, including on the shared day keys.",
              "The 95% intervals use the same 2,000 participant draws and are conditional on the fitted models.",
              "See `metrics.csv` for ROC-AUC, Brier score and the shared-day check.", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_comparison(results, output):
    #### Require the same assignment and bootstrap files across both windows and both families.
    check_results_destination(output)
    metrics, counts, inputs = [], [], {}
    pairing = None
    for family, name in FAMILIES.items():
        original, old_draws, old_pairing = load_window(results / f"onset_{name}_2022_v1", family, 1, inputs)
        revised, new_draws, new_pairing = load_window(results / f"onset_{name}_today_2022_v1", family, 0, inputs)
        if old_pairing != new_pairing or (pairing is not None and old_pairing != pairing):
            raise ValueError("Participant assignments or draws differ across the compared evaluations")
        pairing = old_pairing
        scores, coverage = compare_metrics(original, revised, old_draws, new_draws, family)
        metrics.append(scores)
        counts.append(coverage)

    metrics, counts = pd.concat(metrics, ignore_index=True), pd.concat(counts, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    counts.to_csv(output / "cohort_counts.csv", index=False)
    write_comparison_report(output, metrics, counts)
    write_json(output / "manifest.json", {"inputs": inputs, "source_sha256": file_sha256(Path(__file__)),
               "files": {path.name: file_sha256(path) for path in sorted(output.iterdir())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare three-day luteal phase onset windows.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "horizon_comparison_2022_v1")
    run_comparison(RESULTS, parser.parse_args().output_dir)
