"""Report B/C benchmark results and optionally compare a compatible A run."""

from __future__ import annotations

import collections
import html
import json
import math
import statistics
from pathlib import Path

from .protocol import OFFICIAL_GROUPS, atomic_write, read_rows

VALID_STATUS = {"ok", "success"}
INCOMPLETE_STATUS = {"pending", "interrupted"}
COMPARABILITY_KEYS = (
    "dataset_id", "dataset_revision", "qwen_id", "qwen_revision",
    "oa2_id", "oa2_revision", "base_commit", "precision", "seed",
)
MANIFEST_ALIASES = {
    "dataset_id": ("dataset.id", "dataset.repo"),
    "dataset_revision": ("dataset.revision", "data_revision"),
    "qwen_id": ("qwen.id", "qwen.repo", "qwen_model_id", "model_id"),
    "qwen_revision": ("qwen.revision", "qwen_model_revision", "model_revision"),
    "oa2_id": ("oa2.id", "oa2.repo", "oa2_model_id"),
    "oa2_revision": ("oa2.revision", "oa2_model_revision"),
    "base_commit": ("sympl_commit", "sympl.commit"),
    "precision": ("runtime.precision", "dtype"),
    "seed": ("tta_seed", "optimizer.seed"),
}


def opt_index(value):
    if not isinstance(value, str):
        return None
    return value.strip().upper()


def load_mode(root, mode):
    path = Path(root) / f"predictions_{mode}.jsonl"
    if not path.is_file():
        return {}
    result = {}
    for row in read_rows(path):
        sid = str(row["sample_id"])
        if row.get("mode") != mode:
            raise ValueError(f"Unexpected mode for {sid} in {path}")
        if sid in result:
            raise ValueError(f"Duplicate prediction for {(sid, mode)} in {path}")
        result[sid] = row
    return result


def parse_hits(benchmark, predictions):
    hits, status = {}, {}
    for sid, expected in benchmark.items():
        row = predictions.get(sid)
        if row is None:
            status[sid], hits[sid] = "missing", False
            continue
        state = row.get("status", "unknown_status")
        prediction = opt_index(row.get("prediction"))
        if state in VALID_STATUS and prediction not in expected["choices"]:
            state = "invalid_prediction"
        status[sid] = state
        hits[sid] = state in VALID_STATUS and prediction == opt_index(expected["answer"])
    return hits, status


def groups_for(benchmark):
    groups = collections.defaultdict(list)
    for sid, expected in benchmark.items():
        groups[expected["circular_group"]].append(sid)
    pairs = {}
    for gid in groups:
        if not gid.endswith("-flip") and gid + "-flip" in groups:
            pairs[gid] = (gid, gid + "-flip")
    return groups, pairs


def unit_hits(hits, groups, pairs):
    circular = {gid: all(hits[sid] for sid in members) for gid, members in groups.items()}
    paired = {pid: all(circular[gid] for gid in members) for pid, members in pairs.items()}
    return {"row": hits, "circular_group": circular, "joint_original_flip": paired}


def accuracy(correct, total):
    return 100 * correct / total if total else None


def metrics(benchmark, predictions, *, official):
    hits, status = parse_hits(benchmark, predictions)
    groups, pairs = groups_for(benchmark)
    units = unit_hits(hits, groups, pairs)
    completed = {sid for sid, state in status.items() if state not in {"missing", *INCOMPLETE_STATUS}}
    scored = {sid for sid, state in status.items() if state in VALID_STATUS}
    timings = sorted(float(predictions[sid]["elapsed_s"]) for sid in completed
                     if isinstance(predictions[sid].get("elapsed_s"), (int, float))
                     and math.isfinite(predictions[sid]["elapsed_s"]) and predictions[sid]["elapsed_s"] >= 0)
    categories = {gid: benchmark[sids[0]]["category"] for gid, sids in groups.items()}
    group_correct = units["circular_group"]
    paired_correct = units["joint_original_flip"]
    groups_complete = sum(all(sid in completed for sid in sids) for sids in groups.values())
    by_group = dict(Overall=set(categories.values()), **{k: set(v) for k, v in OFFICIAL_GROUPS.items()},
                    **{v: {v} for v in sorted(set(categories.values()))})
    breakdown = {}
    for name, member_categories in by_group.items():
        gids = [gid for gid, category in categories.items() if category in member_categories]
        correct = sum(group_correct[gid] for gid in gids)
        pct = accuracy(correct, len(gids)) if official else None
        breakdown[name] = {"groups": len(gids), "correct": correct,
                           "accuracy_pct": pct, "official_pct_1dp": round(pct, 1) if pct is not None else None}
    steps = collections.Counter(str(predictions[sid]["optimizer_steps"]) for sid in completed
                                if "optimizer_steps" in predictions[sid])
    return {
        "expected_rows": len(benchmark), "completed_rows": len(completed), "valid_predictions": len(scored),
        "coverage_pct": accuracy(len(scored), len(benchmark)),
        "status_counts": dict(sorted(collections.Counter(status.values()).items())),
        "row_correct": sum(hits.values()), "row_accuracy_pct": accuracy(sum(hits.values()), len(benchmark)),
        "official_circular_score_available": official,
        "official_circular_complete": official and groups_complete == len(groups),
        "official_circular_groups_complete": groups_complete if official else None,
        "official_circular_scores": breakdown if official else None,
        "joint_original_flip": {
            "pairs": len(pairs), "both_correct": sum(paired_correct.values()),
            "both_correct_pct": accuracy(sum(paired_correct.values()), len(pairs)),
        } if official else None,
        "elapsed_s": {
            "rows_measured": len(timings), "total": math.fsum(timings),
            "mean_per_row": statistics.fmean(timings) if timings else None,
            "median_per_row": statistics.median(timings) if timings else None,
            "p95_per_row": timings[math.ceil(0.95 * len(timings)) - 1] if timings else None,
        },
        "optimizer_steps_histogram": dict(sorted(steps.items())),
    }


def compare(benchmark, before, after, *, official):
    before_hits, before_status = parse_hits(benchmark, before)
    after_hits, after_status = parse_hits(benchmark, after)
    common = {sid for sid in benchmark if before_status[sid] not in {"missing", *INCOMPLETE_STATUS}
              and after_status[sid] not in {"missing", *INCOMPLETE_STATUS}}
    groups, pairs = groups_for(benchmark)
    a, b = unit_hits(before_hits, groups, pairs), unit_hits(after_hits, groups, pairs)
    comparable = {"row": common}
    if official:
        comparable["circular_group"] = {gid for gid, sids in groups.items() if set(sids) <= common}
        comparable["joint_original_flip"] = {pid for pid, gids in pairs.items()
                                            if set(gids) <= comparable["circular_group"]}
    details = {}
    for name, ids in comparable.items():
        repaired = sorted(sid for sid in ids if b[name][sid] and not a[name][sid])
        broken = sorted(sid for sid in ids if a[name][sid] and not b[name][sid])
        details[name] = {"comparable": len(ids), "total": len(a[name]), "repairs": len(repaired),
                         "breaks": len(broken), "repair_ids": repaired, "break_ids": broken}
    return details


def lookup(obj, key):
    for name in (key, *MANIFEST_ALIASES.get(key, ())):
        item = obj
        for part in name.split("."):
            item = item.get(part) if isinstance(item, dict) else None
        if item is not None:
            return item
    return None


def prompt_identity(manifest):
    prompt = manifest.get("prompt_init") or {}
    if not isinstance(prompt, dict):
        return None
    ids = prompt.get("token_ids", prompt.get("init_token_ids", manifest.get("prompt_init_token_ids")))
    digest = prompt.get("embedding_sha256", prompt.get("sha256", manifest.get("prompt_init_sha256")))
    if not isinstance(ids, list) or len(ids) != 4 or any(type(i) is not int for i in ids):
        return None
    return (ids, digest) if isinstance(digest, str) and digest else None


def object_hashes(row):
    records = row.get("object_trace", row.get("objects"))
    if not isinstance(records, list):
        return None
    result = {}
    for obj in records:
        identity = obj.get("object_id")
        if identity is None or str(identity) in result:
            return None
        result[str(identity)] = obj
    return result


def assess_compatibility(benchmark, manifest, c, a_manifest, a):
    fields = {}
    for key in COMPARABILITY_KEYS:
        expected, incoming = lookup(manifest, key), lookup(a_manifest, key)
        if expected is None or incoming is None or incoming != expected:
            fields[key] = {"BC": expected, "A": incoming}
    expected, incoming = prompt_identity(manifest), prompt_identity(a_manifest)
    if expected is None or incoming is None or incoming != expected:
        fields["prompt_init"] = {"BC": expected, "A": incoming}
    expected_ids = set(benchmark)
    ids = {"missing_from_A": sorted(expected_ids.difference(a)), "extra_in_A": sorted(set(a) - expected_ids),
           "missing_from_C": sorted(expected_ids.difference(c)), "extra_in_C": sorted(set(c) - expected_ids)}
    hash_diff = []
    for sid in sorted(set(c).intersection(a, expected_ids)):
        c_objects, a_objects = object_hashes(c[sid]), object_hashes(a[sid])
        if c_objects is None or a_objects is None:
            hash_diff.append({"sample_id": sid, "issue": "Missing or ambiguous object trace"})
            continue
        if c_objects.keys() != a_objects.keys():
            hash_diff.append({"sample_id": sid, "issue": "Object IDs differ", "C": sorted(c_objects), "A": sorted(a_objects)})
            continue
        for oid, a_object in a_objects.items():
            c_object = c_objects[oid]
            # A may have scored just the native/original grid. Compare all of
            # its declared grid hashes, and always require proposal + native grid.
            shared = {key for key in a_object if key.endswith("grid_hash") and a_object[key] is not None}
            for key in sorted(shared | {"proposal_hash", "original_grid_hash"}):
                expected, incoming = c_object.get(key), a_object.get(key)
                if (key == "original_grid_hash" and expected is None and incoming is None
                        and c_object.get("route") == a_object.get("route") == "empty"):
                    continue
                if expected is None or incoming is None or incoming != expected:
                    hash_diff.append({"sample_id": sid, "object_id": oid, "field": key, "C": expected, "A": incoming})
    return {"compatible": not fields and not any(ids.values()) and not hash_diff,
            "manifest_mismatches": fields, "id_mismatches": ids, "hash_mismatches": hash_diff}


def optional_a_directory(explicit):
    if explicit is not None:
        return Path(explicit)
    candidates = sorted({path.parent for path in Path("/kaggle/input").rglob("predictions_A.jsonl")})
    if len(candidates) > 1:
        raise ValueError(f"Multiple A outputs attached: {candidates}. Set OPTIONAL_A explicitly.")
    return candidates[0] if candidates else None


def verify_bc_input_identity(b, c):
    """Check grids and prompts for every shared object with recorded evidence."""
    fields = ("proposal_hash", "original_grid_hash", "flip_grid_hash", "shuffle_grid_hash",
              "shuffled_grid_hash", "flip_shuffle_grid_hash", "flip_shuffled_grid_hash", "permutation")
    mismatches = []
    checked = 0
    for sid in sorted(b.keys() & c.keys()):
        b_objects, c_objects = object_hashes(b[sid]), object_hashes(c[sid])
        if b_objects is None or c_objects is None:
            continue
        if b_objects.keys() != c_objects.keys():
            mismatches.append({"sample_id": sid, "issue": "Object IDs differ", "B": sorted(b_objects), "C": sorted(c_objects)})
        for oid in sorted(b_objects.keys() & c_objects.keys()):
            before, after = b_objects[oid], c_objects[oid]
            for field in fields:
                if before.get(field) != after.get(field):
                    mismatches.append({"sample_id": sid, "object_id": oid, "field": field})
            for field in ("grid_hash", "prompt_hash", "displayed_to_original"):
                views = ({k: v.get(field) for k, v in obj.get("views", {}).items()} for obj in (before, after))
                b_views, c_views = views
                if b_views != c_views:
                    mismatches.append({"sample_id": sid, "object_id": oid, "view_field": field})
            checked += 1
    return {"objects_checked": checked, "mismatches": mismatches}


def write_html(output, report):
    def safe(value):
        return html.escape(str(value))

    body = ["<!doctype html><html lang='en'><meta charset='utf-8'>",
            "<meta name='viewport' content='width=device-width, initial-scale=1'>",
            "<title>SymPL + OA2 · B/C</title><style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:1rem}"
            "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #cbd5e1;text-align:left;padding:.6rem}"
            "pre{overflow:auto;background:#f1f5f9;padding:1rem}p{max-width:75ch}</style><h1>SymPL + OA2 · B/C</h1>",
            "<p>" + safe(report["scope"]) + "</p>",
            "<p>" + safe(report["comparison_note"]) + "</p>",
            "<table><tr><th>Mode</th><th>Valid / expected</th><th>Row accuracy</th><th>Circular score</th>"
            "<th>Original + flip both correct</th><th>Mean seconds</th></tr>"]
    for mode, result in report["modes"].items():
        circular = (result["official_circular_scores"] or {}).get("Overall", {}).get("accuracy_pct")
        both = result["joint_original_flip"] or {}
        seconds = result["elapsed_s"]["mean_per_row"]
        fields = (mode, f"{result['valid_predictions']}/{result['expected_rows']}",
                  f"{result['row_accuracy_pct']:.2f}%" if result["row_accuracy_pct"] is not None else "—",
                  f"{circular:.2f}%" if circular is not None else "—",
                  f"{both['both_correct']}/{both['pairs']}" if both else "—",
                  f"{seconds:.2f}" if seconds is not None else "—")
        body.append("<tr>" + "".join(f"<td>{safe(value)}</td>" for value in fields) + "</tr>")
    body.append("</table>")
    a = report.get("A_compatibility")
    if a:
        title = "Compatible A output" if a["compatible"] else "A output is not comparable"
        body.append(f"<h2>{title}</h2><pre>{safe(json.dumps(a, indent=2, ensure_ascii=False))}</pre>")
    if report["BC_input_identity"]["mismatches"]:
        body.append("<h2>B/C input differences</h2><pre>" + safe(json.dumps(report["BC_input_identity"], indent=2)) + "</pre>")
    body.append("<h2>Coverage, timing, repairs and breaks</h2>")
    body.append("<pre>" + safe(json.dumps({"modes": report["modes"], "comparisons": report["comparisons"]},
                                         indent=2, ensure_ascii=False)) + "</pre></html>")
    atomic_write(output / "report.html", "\n".join(body).encode("utf-8"))


def build_report(output, rows, optional_a=None):
    output = Path(output)
    benchmark = {str(row["sample_id"]): row for row in rows}
    if not benchmark or len(benchmark) != len(rows):
        raise ValueError("Report requires nonempty, unique benchmark rows")
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8-sig"))
    official = all("trace_samples_sha256" not in row for row in rows)
    b, c = load_mode(output, "B"), load_mode(output, "C")
    for mode, predictions in (("B", b), ("C", c)):
        if set(predictions).difference(benchmark):
            raise ValueError(f"Unexpected prediction IDs for mode {mode}")
    c0 = {sid: dict(row, prediction=row["pre_update_prediction"],
                    status=row.get("pre_update_status", "ok" if row["pre_update_prediction"] is not None else "error"), optimizer_steps=0,
                    elapsed_s=row.get("pre_update_elapsed_s"))
          for sid, row in c.items() if "pre_update_prediction" in row}
    report = {
        "scope": "Full pinned 3DSRBench circular TSV" if official else "Ten lexicographically selected historical trace inputs",
        "scoring": "Exact option hit for each row. Circular hit requires all official option permutations correct. "
                   "Original and benchmark-flip groups are scored independently. Missing rows/results count as misses in the full denominator.",
        "comparison_note": "C–B combines the effect of updating the soft prompt with the difference between original-grid inference and B’s four-view average. "
                           "C–C_before_update compares original-grid predictions before and after the update.",
        "modes": {"B": metrics(benchmark, b, official=official), "C": metrics(benchmark, c, official=official)},
        "comparisons": {"C_minus_B": compare(benchmark, b, c, official=official)},
        "BC_input_identity": verify_bc_input_identity(b, c),
    }
    if c0:
        report["modes"]["C_before_update"] = metrics(benchmark, c0, official=official)
        report["comparisons"]["C_minus_C_before_update"] = compare(benchmark, c0, c, official=official)
    try:
        a_root = optional_a_directory(optional_a)
    except ValueError as error:
        report["A_compatibility"] = {"compatible": False, "error": str(error)}
        a_root = None
    if a_root is not None:
        try:
            a_manifest = json.loads((a_root / "run_manifest.json").read_text(encoding="utf-8-sig"))
            a = load_mode(a_root, "A")
            check = assess_compatibility(benchmark, manifest, c, a_manifest, a)
        except (OSError, ValueError, KeyError, TypeError) as error:
            check = {"compatible": False, "error": str(error)}
        report["A_compatibility"] = check
        if check["compatible"]:
            report["modes"]["A"] = metrics(benchmark, a, official=official)
            report["comparisons"]["C_minus_A"] = compare(benchmark, a, c, official=official)
    atomic_write(output / "report.json", (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    write_html(output, report)
    return report
