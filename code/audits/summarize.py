
"""Recalculate the main audit summaries from the released per-object JSON."""
import json
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "audits"


def load(name):
    with (RESULTS / (name + ".json")).open(encoding="utf-8") as handle:
        return json.load(handle)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    scans = load("independent_scan_metrics")
    require(scans["n_evaluated"] == scans["n_expected"] == 90, "Incomplete scan audit")
    for rule in ("teacher_coverage", "pred_peak_0.3"):
        print(f"\nIndependent GSO scans ({rule})")
        for model in ("D8", "M3b_gamma15"):
            observations = [
                values[f"{model}/{rule}"] for values in scans["per_object"].values()
                if values[f"{model}/{rule}"] is not None
            ]
            print(model, len(observations), f'Chamfer {median(row["chamfer"] for row in observations):.5f}',
                  f'F1 {median(row["f1_at_0.02"] for row in observations):.5f}')

    print("\nCanonical teacher-cloud Chamfer")
    corrected = load("teacher_cloud_unit_correction")
    for split, fold in corrected.items():
        require(fold["n"] == 90 and fold["legacy_cloud_max_reconstruction_error"] < 1e-5, split)
        for model in fold["medians"]:
            model_rows = [row[model] for row in fold["per_object"].values()]
            value = median(r["chamfer_corrected"] for r in model_rows if r["chamfer_corrected"] is not None)
            print(f"{split} {model}: {value:.5f}")

    print("\nCandidate ranking using original images")
    ranking = load("image_reranking_all_originals")
    for split, result in ranking.items():
        require(result["n_evaluated"] == 90 and not result["input_provenance"]["rerendered"], split)
        for weight in ("1", "8"):
            rows = [row[weight] for row in result["per_object"].values()]
            first, selected, oracle, coverage = (
                median(row[key] for row in rows)
                for key in ("first", "image_selected", "oracle", "empirical_90pct_coverage")
            )
            print(f"{split} CFG={weight}: {first:.5f} / {selected:.5f} / {oracle:.5f}; coverage {coverage:.1%}")

    for filename in ("matched_representation_full_originals", "matched_representation_peak_strata"):
        print(f"\nFrozen-encoder comparison ({filename})")
        dataset = load(filename)
        require(dataset["coverage"] == {"train": 819, "val": 90, "test": 90}, "Incorrect split size")
        require(all(not x["rerendered"] for x in dataset["input_provenance"].values()), "Regenerated inputs")
        for model in ("single_depth", "three_layer", "sop"):
            runs = [r for r in dataset["runs"] if r["mode"] == model]
            require({r["seed"] for r in runs} == {7, 19, 42} and len(runs) == 3, "Incomplete seed coverage")
            groups = ["all"] if "peak_strata" not in runs[0] else ["all", "two_separated_peaks", "other_covered"]
            for group in groups:
                rows = [
                    r["per_object"]["test"] if group == "all" else r["peak_strata"]["test"][group]
                    for r in runs
                ]
                depth, radial = (median(median(v[metric] for v in run.values()) for run in rows)
                                 for metric in ("depth", "radial_w1"))
                print(f"{model} {group}: {len(rows[0])} objects, depth {depth:.5f}, radial W1 {radial:.5f}")

    print("\nUnconditional generation")
    totals = load("distribution_metrics")["runs"]
    for model in ("m2_ddim", "matched_whitened_gaussian"):
        rows = [row for row in totals if row["model"] == model]
        print(f'{model}: median MMD {median(row["mmd"] for row in rows):.5f}, '
              f'coverage {[round(row["coverage"] * 90) for row in rows]}/90, '
              f'finite outputs {[row["nonempty"] for row in rows]}')


if __name__ == "__main__":
    main()
