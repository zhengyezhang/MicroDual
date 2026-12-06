"""Compare matched K439B cross-sections and area errors across analysis runs."""

import argparse
import csv
from itertools import permutations
from pathlib import Path

from .common import write_csv, write_json
from .metrics import mean


def table(path):
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        required=True,
        help="Output directories of analysis.k439b with distinct names",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    names = [d.name for d in args.runs]
    if len(set(names)) != len(names) or len(names) < 2:
        cli.error("Supply at least two runs with different directory names")
    errors, area, missed = {}, {}, {}
    baseline = None
    for name, path in zip(names, args.runs):
        fields = {v["id"]: v for v in table(path / "fields.csv")}
        groups = {iid: row["group"] for iid, row in fields.items()}
        ref = {
            (v["id"], v["region_id"]): (v["diameter_nm"], v["interior"])
            for v in table(path / "regions.csv")
            if v["population"] == "ref"
        }
        fine = {(v["id"], v["region_id"]): v["status"] for v in table(path / "fine_objects.csv")}
        if baseline is None:
            baseline = groups, ref, set(fine)
        elif (groups, ref, set(fine)) != baseline:
            raise ValueError(f"{name} does not use the same reference sections, sizes and groups")
        area[name] = {iid: float(v["area_MAE_pp"]) for iid, v in fields.items()}
        missed[name] = {key for key, status in fine.items() if status == "omitted"}
        errors[name] = {
            (v["id"], v["ref_id"]): abs(float(v["diameter_error_nm"]))
            for v in table(path / "matched_pairs.csv")
        }

    common = set.intersection(*(set(values) for values in errors.values()))
    interior = {key for key in common if ref[key][1] == "1"}
    report, rows = {}, []
    for label, subset in (
        ("complete", common),
        ("interior", interior),
        ("fine", common & set(fine)),
    ):
        averages = {}
        for name in names:
            per_field = []
            for iid in fields:
                values = [errors[name][key] for key in sorted(subset) if key[0] == iid]
                score = mean(values)
                per_field.append(score)
                rows.append(
                    dict(population=label, run=name, id=iid, matched=len(values), MAE_nm=score)
                )
            averages[name] = mean(per_field)
        report[label] = dict(common_matches=len(subset), field_mean_MAE_nm=averages)
    contrasts = []
    for name, other in permutations(names, 2):
        recovered = missed[other] - missed[name]
        omissions = {}
        if all(groups.values()) and len(set(groups.values())) > 1:
            for group in sorted(set(groups.values())):
                omissions[group] = mean(
                    area[name][iid] - area[other][iid] for iid in fields if groups[iid] != group
                )
        contrasts.append(
            dict(
                run=name,
                other=other,
                detected_fine_missed_by_other=len(recovered),
                matched_fine_missed_by_other=len(recovered & errors[name].keys()),
                area_MAE_minus_other_pp_by_omitted_group=omissions,
            )
        )
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "common_matches_by_field.csv", rows)
    write_json(args.out / "comparison.json", dict(common=report, contrasts=contrasts))


if __name__ == "__main__":
    main()
