"""Prepare the pinned 3DSRBench circular release and the legacy Kaggle sanity input."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DATASET_ID = "ccvl/3DSRBench"
DATASET_REVISION = "5c90e422b68d0484d50a3ff06b3096ea7d288026"
DATASET_FILE = "3dsrbench_v1_vlmevalkit_circular.tsv"
DATASET_TSV_SHA256 = "5e25853ab24d8410379773a881d5d15e5ee5d0b9ea6031902e08dbc9565ced77"
SANITY_DATASET = "ltrnnguyn/sc203-apc-trace-for-ablation"
OFFICIAL_GROUPS = {
    "height": ("height_higher",),
    "location": ("location_above", "location_closer_to_camera", "location_next_to"),
    "orientation": ("orientation_in_front_of", "orientation_on_the_left", "orientation_viewpoint"),
    "multi_object": (
        "multi_object_closer_to", "multi_object_facing", "multi_object_viewpoint_towards_object",
        "multi_object_parallel", "multi_object_same_direction",
    ),
}
CATEGORIES = {name for family in OFFICIAL_GROUPS.values() for name in family}


def atomic_write(path, contents):
    """Replace a completed file in its destination directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def jsonl_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode("utf-8")


def write_rows(path, rows):
    atomic_write(path, jsonl_bytes(rows))


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def circular_group(qid):
    # The published evaluator removes only the final option rotation suffix.
    # The base and benchmark '-flip' IDs must remain separate circular groups.
    return re.sub(r"-\d$", "", qid)


def flip_pair(qid):
    return circular_group(qid).removesuffix("-flip")


def make_row(sample_id, qid, category, question, choices, answer):
    gid = circular_group(qid)
    return dict(sample_id=str(sample_id), qid=qid, question_id=qid, category=category,
                task=category, question=question, choices=choices, answer=answer,
                circular_group=gid, flip_pair=flip_pair(qid), benchmark_flip=gid.endswith("-flip"))


def store_image(root, data):
    digest = sha256(data)
    path = root / "images" / (digest + ".img")
    if not path.is_file() or path.stat().st_size != len(data):
        atomic_write(path, data)
    return digest, str(path)


def validate_circular_suite(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["circular_group"]].append(row)
    for gid, group in groups.items():
        reference = group[0]
        signatures = {tuple(row["choices"].items()) for row in group}
        correct_answer = reference["choices"][reference["answer"]]
        if len(group) != len(reference["choices"]) or len(signatures) != len(group):
            raise ValueError(f"Incomplete or duplicate 3DSRBench option permutations for {gid!r}")
        if any(row["image_sha256"] != reference["image_sha256"] or
               row["category"] != reference["category"] or row["question"] != reference["question"] or
               sorted(row["choices"].values()) != sorted(reference["choices"].values()) or
               row["choices"][row["answer"]] != correct_answer for row in group):
            raise ValueError(f"Inconsistent image, question, category or answer within circular group {gid!r}")


def prepare_full(root, *, tsv=None):
    """Materialize all official rotations with the exact encoded image from each row.

    In the circular release an image is either base64 bytes or a reference to
    another numeric TSV index. The benchmark's own horizontal augmentations
    are already encoded here. Selector-grid TTA is a separate operation.
    """
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if tsv is None:
        from huggingface_hub import hf_hub_download

        tsv = hf_hub_download(repo_id=DATASET_ID, repo_type="dataset", filename=DATASET_FILE,
                              revision=DATASET_REVISION, cache_dir=root / "hf_cache")
    tsv = Path(tsv)
    if tsv.is_dir():
        tsv = tsv / DATASET_FILE
    if file_sha256(tsv) != DATASET_TSV_SHA256:
        raise ValueError("Circular TSV differs from the pinned ccvl/3DSRBench release")
    csv.field_size_limit(2**31 - 1)
    rows, direct, references = [], {}, {}
    with tsv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"index", "qid", "category", "image", "question", "answer", "A", "B"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected official circular TSV columns, got {reader.fieldnames}")
        for source in reader:
            sid, qid = source["index"].strip(), source["qid"].strip()
            if not sid or sid in direct or sid in references or not qid:
                raise ValueError(f"Empty/duplicate circular TSV ID: {sid!r}, {qid!r}")
            image = source["image"].strip()
            if image.isdigit():
                references[sid] = image
            else:
                direct[sid] = store_image(root, base64.b64decode(image.split(",")[-1], validate=True))
            choices = {key: value for key in "ABCD" if (value := (source.get(key) or "").strip())
                       and value.casefold() not in {"none", "nan", "null"}}
            answer = source["answer"].strip().upper()
            if len(choices) not in (2, 4) or answer not in choices or source["category"] not in CATEGORIES:
                raise ValueError(f"Unknown category or invalid choices in official TSV row {sid}")
            rows.append(make_row(sid, qid, source["category"], source["question"], choices, answer))
    for row in rows:
        sid = row["sample_id"]
        source = sid
        visited = {sid}
        while source in references:
            source = references[source]
            if source in visited:
                raise ValueError(f"Cyclic image reference for {sid}")
            visited.add(source)
        if source not in direct:
            raise ValueError(f"Missing image reference {source!r} for {sid}")
        row["image_sha256"], row["image_path"] = direct[source]
    if not rows or {row["category"] for row in rows} != CATEGORIES:
        raise ValueError("Circular TSV must contain the full official set of categories")
    validate_circular_suite(rows)
    return rows


def locate_trace_bundle(input_root="/kaggle/input"):
    paths = list(Path(input_root).rglob("sc203_apc_trace120.zip"))
    paths.extend(path.parent for path in Path(input_root).rglob("bundle.json")
                 if (path.parent / "samples.jsonl").is_file())
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one mounted trace bundle, found {paths}. Set TRACE_INPUT explicitly.")
    return paths[0]


def sanity_from_bundle(root, get):
    raw = get("samples.jsonl")
    metadata = json.loads(get("bundle.json"))
    files = metadata["files"]
    if files.get("samples.jsonl") != sha256(raw):
        raise ValueError("Trace samples.jsonl hash mismatch")
    records = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    unique = {}
    for row in records:
        sid = str(row["sample_id"])
        if sid in unique and row != unique[sid]:
            raise ValueError(f"Conflicting trace entries for {sid}")
        unique[sid] = row
    if len(unique) != 120:
        raise ValueError(f"Expected the historical 120-case trace bundle, got {len(unique)} unique IDs")
    chosen = []
    for sid in sorted(unique)[:10]:
        old = unique[sid]
        image = old["image_path"]
        data = get(image)
        if files.get(image) != sha256(data):
            raise ValueError(f"Trace RGB file hash mismatch for sample {sid}")
        row = make_row(sid, old["question_id"], old["category"], old["question"], old["choices"], old["answer"])
        row["image_sha256"], row["image_path"] = store_image(root, data)
        row["task"] = old["paper_task"]
        row["paper_task"] = old["paper_task"]
        row["question_transform"] = old.get("question_transform", "unchanged")
        row["source_question"] = old.get("source_question", old["question"])
        row["trace_samples_sha256"] = sha256(raw)
        chosen.append(row)
    return chosen


def prepare_sanity(root, bundle=None):
    root = Path(root).resolve()
    bundle = Path(bundle) if bundle is not None else locate_trace_bundle()
    if bundle.is_dir():
        resolved = bundle.resolve()

        def get(name):
            path = (resolved / name).resolve()
            if not path.is_relative_to(resolved):
                raise ValueError(f"Trace path escapes bundle: {name!r}")
            return path.read_bytes()

        return sanity_from_bundle(root, get)
    with zipfile.ZipFile(bundle) as archive:
        manifests = [Path(name) for name in archive.namelist() if Path(name).name == "bundle.json"]
        if len(manifests) != 1:
            raise ValueError("Expected one bundle.json inside the trace ZIP")
        prefix = manifests[0].parent
        return sanity_from_bundle(root, lambda name: archive.read((prefix / name).as_posix()))
