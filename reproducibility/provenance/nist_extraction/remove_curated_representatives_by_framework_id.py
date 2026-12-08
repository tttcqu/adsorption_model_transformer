#!/usr/bin/env python
"""Remove curated representative experimental isotherms by generated framework_id."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


ROOT = Path(r"E:\raspadata\totalset_all")
DEFAULT_SELECTED_DIR = ROOT / "nist_isodb_results" / "representative_isotherms"


def norm_id(value: object) -> str:
    stem = Path(str(value or "")).stem
    stem = re.sub(r"(?i)(_clean|_manual|_ion_[ab]|_freeonly|_iononly|_asr)$", "", stem)
    return re.sub(r"[^A-Za-z0-9]+", "", stem).upper()


def generated_framework_id(row: pd.Series) -> str:
    base_id = norm_id(row["cif_file"])
    iso_stem = norm_id(row["nist_isotherm_basename"])[:32]
    return f"exp:{base_id}:{row['gas_key']}:{iso_stem}"


def load_ids(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return set(re.findall(r"exp:[A-Za-z0-9]+:[A-Za-z0-9_-]+:[A-Za-z0-9]+", text))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-dir", type=Path, default=DEFAULT_SELECTED_DIR)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--reason", default="removed_after_prediction_error_review")
    args = parser.parse_args()

    remove_ids = load_ids(args.ids_file)
    selected_path = args.selected_dir / "curated_selected_representative_isotherms.csv"
    points_path = args.selected_dir / "curated_selected_representative_points.csv"
    selected = pd.read_csv(selected_path, low_memory=False)
    points = pd.read_csv(points_path, low_memory=False)

    # selected uses gas, points uses gas; the training master maps n-butane to butane.
    gas_map = {"n-butane": "butane"}
    selected["gas_key"] = selected["gas"].replace(gas_map)
    selected["generated_framework_id"] = selected.apply(generated_framework_id, axis=1)
    rejected = selected[selected["generated_framework_id"].isin(remove_ids)].copy()
    kept = selected[~selected["generated_framework_id"].isin(remove_ids)].copy()

    rejected_iso = set(rejected["nist_isotherm_basename"].astype(str))
    curated_points = points[~points["nist_isotherm_basename"].astype(str).isin(rejected_iso)].copy()
    rejected_points = points[points["nist_isotherm_basename"].astype(str).isin(rejected_iso)].copy()

    rejected["curation_reasons"] = args.reason
    rejected_points["curation_reasons"] = args.reason

    kept.drop(columns=["gas_key"], errors="ignore").to_csv(selected_path, index=False, encoding="utf-8-sig")
    curated_points.to_csv(points_path, index=False, encoding="utf-8-sig")
    rejected.to_csv(args.selected_dir / "curated_rejected_after_prediction_review_isotherms.csv", index=False, encoding="utf-8-sig")
    rejected_points.to_csv(args.selected_dir / "curated_rejected_after_prediction_review_points.csv", index=False, encoding="utf-8-sig")

    unmatched = sorted(remove_ids - set(rejected["generated_framework_id"]))
    if unmatched:
        (args.selected_dir / "prediction_review_unmatched_framework_ids.txt").write_text("\n".join(unmatched), encoding="utf-8")

    summary = pd.Series(
        {
            "requested_remove_ids": len(remove_ids),
            "matched_removed_isotherms": len(rejected),
            "unmatched_remove_ids": len(unmatched),
            "kept_isotherms_after_review": len(kept),
            "removed_points_after_review": len(rejected_points),
            "kept_points_after_review": len(curated_points),
        }
    )
    summary.to_csv(args.selected_dir / "prediction_review_removal_summary.csv", header=["value"], encoding="utf-8-sig")
    print(summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

