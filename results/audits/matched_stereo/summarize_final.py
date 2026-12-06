"""Reproduce the numerical comparisons from saved per-object outputs (standard library only)."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
ARMS = ("pair", "joint")
POLICIES = ("geometry", "probability", "coverage")
STRICT = ("000005", "000014", "000017", "000025")
SEED = 260823206


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def quantile(sorted_values, q):
    position = (len(sorted_values) - 1) * q
    i = int(position)
    fraction = position - i
    return sorted_values[i] * (1 - fraction) + sorted_values[i + 1] * fraction


def paired(before, after):
    d = [y - x for x, y in zip(before, after, strict=True)]
    if not d:
        return None
    observed = mean(d)
    rng = Random(SEED)
    samples = sorted(mean(rng.choices(d, k=len(d))) for _ in range(8000))
    flips = sum(
        abs(mean(x * s for x, s in zip(d, signs, strict=True))) >= abs(observed) - 1e-12
        for signs in product((-1, 1), repeat=len(d))
    )
    return {
        "delta": observed,
        "bootstrap95": [quantile(samples, .025), quantile(samples, .975)],
        "higher": sum(x > 1e-12 for x in d),
        "lower": sum(x < -1e-12 for x in d),
        "n": len(d),
        "exact_sign_flip_p": flips / (2 ** len(d)),
    }


def compact(stage, group, reference, records, decisions, subset=None):
    rows = {}
    for name in subset or records:
        record = records[name]
        if record["status"] != "scored":
            rows[name] = record
            continue
        measured = record["references"][reference]
        timing = decisions[group][name]
        arms = {}
        for arm in ARMS:
            metrics = measured[arm]
            if any(metrics[policy]["added"] != timing["budget"] for policy in POLICIES):
                raise ValueError(f"Budget mismatch: {stage}/{name}/{arm}")
            arms[arm] = {
                "policies": {policy: metrics[policy] for policy in POLICIES},
                "reachable": metrics["reachable"],
                "seconds": timing["arms"][arm]["end_to_end_seconds"],
            }
        rows[name] = {"status": "scored", "budget": timing["budget"], "arms": arms}
    return rows


def collect(root):
    full = {}
    provenance = {}
    for stage in ("archive", "fresh"):
        results_path = root / f"results_{stage}.json"
        choices_path = root / f"decisions_{stage}.json"
        banks_path = root / f"banks_{stage}.json"
        protocol_path = root / "protocol.json"
        results, choices = read(results_path), read(choices_path)
        if results["selections_sha256"] != digest(choices_path):
            raise ValueError(f"Changed selections: {stage}")
        if choices["candidates_sha256"] != digest(banks_path) or choices["protocol_sha256"] != digest(protocol_path):
            raise ValueError(f"Changed inputs: {stage}")
        if stage == "archive":
            raw = read(root / "development.json")["objects"]
            dev = {name.removeprefix("wide_"): {"status": "scored", "references": {"scan": value}}
                   for name, value in raw.items()}
            full["3dlf_development"] = compact(stage, "3dlf", "scan", dev, choices["cohorts"])
            for key, ref in (("cad", "models_cad"), ("rgbd", "models_reconst")):
                archive = results["cohorts"]["tless"]
                full[f"tless_{key}"] = compact(stage, "tless", ref, archive, choices["cohorts"])
                full[f"tless_{key}_strict"] = compact(stage, "tless", ref, archive, choices["cohorts"], STRICT)
        else:
            full["skoltech_fresh"] = compact(stage, "skoltech", "scanner", results["cohorts"]["skoltech"], choices["cohorts"])
        provenance[stage] = {p.name: digest(p) for p in (results_path, choices_path, banks_path, protocol_path)}
    plan_path = root / "fresh_skoltech" / "plan.json"
    plan = read(plan_path)
    if set(full["skoltech_fresh"]) != set(plan["scenes"]):
        raise ValueError("Fresh evaluation and acquisition cohorts differ")
    acquisition = {}
    for name, row in plan["scenes"].items():
        frames = row["base"] + row["far"]["frames"] + row["near"]["frames"]
        acquisition[name] = {
            "frames": frames,
            "trajectory_width_deg": row["full_trajectory_angular_width_deg"],
            "near_gap_deg": row["near"]["gap_deg"],
            "far_gap_deg": row["far"]["gap_deg"],
        }
    return {"cohorts": full, "fresh_acquisition": acquisition, "provenance": provenance}


def summarize(source):
    cohorts = {}
    for name, rows in source["cohorts"].items():
        measured = [row["arms"] for row in rows.values() if row["status"] == "scored"]
        summary = {
            "objects": len(measured),
            "excluded": {key: row for key, row in rows.items() if row["status"] != "scored"},
        }
        if not measured:
            cohorts[name] = summary
            continue

        def scores(arm, policy, metric="residual_recall"):
            return [row[arm]["policies"][policy][metric] for row in measured]

        for arm in ARMS:
            summary[arm] = {
                "median_seconds": median(row[arm]["seconds"] for row in measured),
                "mean_reachable": mean(row[arm]["reachable"] for row in measured),
                "policies": {p: {
                    m: mean(scores(arm, p, m)) for m in ("residual_recall", "f1", "precision", "cd")
                } for p in POLICIES},
                "coverage_minus_geometry": paired(scores(arm, "geometry"), scores(arm, "coverage")),
            }
        summary["joint_minus_pair"] = {p: paired(scores("pair", p), scores("joint", p)) for p in POLICIES}
        summary["joint_minus_pair_f1"] = paired(scores("pair", "coverage", "f1"), scores("joint", "coverage", "f1"))
        summary["median_budget"] = median(row["budget"] for row in rows.values() if row["status"] == "scored")
        cohorts[name] = summary
    return {"cohorts": cohorts, "fresh_acquisition": source["fresh_acquisition"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Verify the local audit and export its per-object data.")
    parser.add_argument("--metrics", type=Path, default=ROOT / "per_object.json")
    parser.add_argument("--output", type=Path, default=ROOT / "summary.json")
    args = parser.parse_args()
    if args.collect:
        dump(args.metrics, collect(ROOT))
    result = summarize(read(args.metrics))
    dump(args.output, result)
    for key, row in result["cohorts"].items():
        print(key, row["objects"], row.get("joint_minus_pair", {}).get("coverage"))


if __name__ == "__main__":
    main()
