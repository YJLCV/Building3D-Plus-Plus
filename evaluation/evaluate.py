"""Evaluate a single Building3D++ prediction set on a CUDA GPU."""

import argparse
import csv
import json
import os
import zlib
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import geometry
import meshes
import semantic
from nearest import gpu_name, nearest


def lower_priority():
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)  # below normal
    elif hasattr(os, "nice"):
        os.nice(5)


def read_manifest(path):
    """One split per CSV; IDs are strings, including any leading zeros."""
    tasks = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        columns = ["uid", "pred", "gt"]
        if rows.fieldnames not in (columns, columns + ["success"]):
            raise ValueError("Expected CSV header: uid,pred,gt")
        for line, record in enumerate(rows, 2):
            uid = record["uid"]
            if not uid or uid != uid.strip() or uid in seen:
                raise ValueError(f"Row {line}: invalid or duplicate uid")
            seen.add(uid)
            if None in record or not record["pred"] or not record["gt"]:
                raise ValueError(f"Row {line}: expected a prediction and ground-truth path")
            task = dict(uid=uid)
            if "success" in record:
                if record["success"] not in ("0", "1"):
                    raise ValueError(f"Row {line}: success must be 0 or 1")
                task["success"] = record["success"] == "1"
            for key in ("pred", "gt"):
                mesh = path.parent / record[key]
                if not mesh.is_file():
                    raise FileNotFoundError(mesh)
                task[key] = mesh
            tasks.append(task)
    if not tasks:
        raise ValueError("Manifest contains no buildings")
    return tasks


def run_one(task, lod):
    uid = task["uid"]
    classes = semantic.CLASSES[lod]
    pred, pl = meshes.load(task["pred"], classes)
    gt, gl = meshes.load(task["gt"], classes)
    seed = zlib.crc32(uid.encode("utf-8"))
    geo, pf, gf, pairs = geometry.evaluate(pred, gt, seed, nearest)
    if "success" in task:
        geo["success"] = task["success"]
    return {
        "uid": uid,
        "geometry": geo,
        "semantic": semantic.evaluate(pl[pf], gl[gf], classes, pairs),
    }


def summary(rows, lod):
    stats, valid = {}, {}
    for key in rows[0]["geometry"]:
        if key == "success":
            continue
        values = np.asarray([r["geometry"][key] for r in rows], dtype=float)
        finite = values[np.isfinite(values)]
        valid[key] = len(finite)
        stats[key] = float(finite.mean()) if len(finite) else None
    result = {
        "protocol": "Building3D++ projected points",
        "lod": lod,
        "classes": {c: semantic.NAMES[c] for c in semantic.CLASSES[lod]},
        "num_valid": len(rows),
        "points": geometry.SURFACE_POINTS,
        "edge_points": geometry.EDGE_POINTS,
        "seed": "CRC32(UTF-8 UID)",
        "geometry_tolerance_ratio": geometry.TOLERANCE_RATIO,
        "semantic_distance_threshold": semantic.THRESHOLD,
        "geometry_valid_counts": valid,
        "geometry": stats,
        "semantic": semantic.aggregate([r["semantic"] for r in rows]),
    }
    if "success" in rows[0]["geometry"]:
        result["decoder_failed"] = sum(not r["geometry"]["success"] for r in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="CSV: uid,pred,gt")
    parser.add_argument("--lod", required=True, choices=semantic.CLASSES)
    parser.add_argument("--output", required=True, type=Path, help="New directory for this run")
    args = parser.parse_args()
    lower_priority()
    tasks = read_manifest(args.manifest)
    print(f"Device: {gpu_name()} | LoD{args.lod} | {len(tasks)} buildings")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with (args.output / "per_building.jsonl").open("x", encoding="utf-8") as out:
        for i, task in enumerate(tasks, 1):
            row = run_one(task, args.lod)
            rows.append(row)
            # Sharp-edge scores may be undefined; do not emit non-standard JSON NaN.
            geo = {k: v if np.isfinite(v) else None for k, v in row["geometry"].items()}
            out.write(json.dumps({**row, "geometry": geo}, allow_nan=False) + "\n")
            if i % 50 == 0 or i == len(tasks):
                out.flush()
                print(f"{i}/{len(tasks)} evaluated", flush=True)
    result = summary(rows, args.lod)
    with (args.output / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(result, out, allow_nan=False, indent=2)
        out.write("\n")
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
