"""Shared inputs and tables for the analysis commands."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--split", required=True, type=Path, help="Dataset split JSON")
    p.add_argument("--data-root", default=Path("data"), type=Path)
    p.add_argument("--predictions", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    return p


def inputs(args, calibrated=False):
    manifest = json.loads(args.split.read_text(encoding="utf-8"))
    records = {r["id"]: r for r in manifest["records"]}
    ids = manifest["splits"]["test"]
    if not ids or len(ids) != len(set(ids)) or len(records) != len(manifest["records"]):
        raise ValueError("Empty test split or duplicate field ID")
    if calibrated and manifest["dataset"] != "gamma":
        raise ValueError("This analysis requires a calibrated K439B split")
    args.out.mkdir(parents=True, exist_ok=True)
    return manifest, records, ids


def read(path, gray=False):
    with Image.open(path) as image:
        return np.array(image.convert("L") if gray else image)


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
