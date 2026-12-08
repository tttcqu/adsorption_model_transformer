#!/usr/bin/env python
"""Create a curated representative-isotherm set from the remaining plot PNGs.

Workflow:
1. Inspect representative plots grouped by gas.
2. Delete problematic PNGs from representative_isotherm_plots_by_gas/<gas>/,
3. Run this script. Any selected representative whose PNG is missing is removed
   from the curated experimental point set. Optionally, a manual reject list can
   also be applied.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


ROOT = Path(r"E:\raspadata\totalset_all\nist_isodb_results")
DEFAULT_SELECTED_DIR = ROOT / "representative_isotherms"
DEFAULT_PLOT_DIR = ROOT / "representative_isotherm_plots_by_gas"


def slug(value: object, limit: int = 140) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip())
    text = re.sub(r"_+", "_", text).strip("._")
    return (text or "unknown")[:limit]


def load_manual_rejects(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().replace("\\", "/")
        if not line or line.startswith("#"):
            continue
        if line.lower().endswith(".png"):
            line = line[:-4]
        out.add(line)
    return out


def expected_rel_stem(row: pd.Series) -> str:
    return f"{slug(row['gas'])}/{slug(row['cif_file'])}__{slug(row['nist_material_name'])}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-dir", type=Path, default=DEFAULT_SELECTED_DIR)
    parser.add_argument("--plot-dir", type=Path, default=DEFAULT_PLOT_DIR)
    parser.add_argument("--manual-rejects", type=Path, default=DEFAULT_SELECTED_DIR / "manual_rejected_plot_stems.txt")
    parser.add_argument("--use-manual-rejects", action="store_true")
    args = parser.parse_args()

    selected_path = args.selected_dir / "selected_representative_isotherms.csv"
    points_path = args.selected_dir / "selected_representative_points.csv"
    index_path = args.plot_dir / "plot_index.csv"
    selected = pd.read_csv(selected_path, low_memory=False)
    points = pd.read_csv(points_path, low_memory=False)
    plot_index = pd.read_csv(index_path, low_memory=False)
    manual_rejects = load_manual_rejects(args.manual_rejects) if args.use_manual_rejects else set()
    relpath_by_iso = dict(zip(plot_index["selected_iso"].astype(str), plot_index["relpath"].astype(str)))

    decisions = []
    keep_iso = set()
    for _, row in selected.iterrows():
        iso_name = str(row["nist_isotherm_basename"])
        relpath = relpath_by_iso.get(iso_name)
        if relpath:
            png = args.plot_dir / relpath
            stem = relpath[:-4] if relpath.lower().endswith(".png") else relpath
        else:
            stem = expected_rel_stem(row)
            png = args.plot_dir / f"{stem}.png"
        reasons = []
        if stem in manual_rejects:
            reasons.append("manual_reject_list")
        if relpath is None:
            reasons.append("not_found_in_plot_index")
        if not png.exists():
            reasons.append("plot_png_missing_or_deleted")
        keep = not reasons
        if keep:
            keep_iso.add(iso_name)
        rec = row.to_dict()
        rec["plot_rel_stem"] = stem
        rec["plot_path"] = str(png)
        rec["curated_keep"] = keep
        rec["curation_reasons"] = ";".join(reasons)
        decisions.append(rec)

    curation = pd.DataFrame(decisions)
    curated_selected = curation[curation["curated_keep"]].drop(columns=["plot_path"])
    rejected = curation[~curation["curated_keep"]]
    curated_points = points[points["nist_isotherm_basename"].astype(str).isin(keep_iso)].copy()

    curation.to_csv(args.selected_dir / "curation_decisions_from_plots.csv", index=False, encoding="utf-8-sig")
    rejected.to_csv(args.selected_dir / "curated_rejected_representative_isotherms.csv", index=False, encoding="utf-8-sig")
    curated_selected.to_csv(args.selected_dir / "curated_selected_representative_isotherms.csv", index=False, encoding="utf-8-sig")
    curated_points.to_csv(args.selected_dir / "curated_selected_representative_points.csv", index=False, encoding="utf-8-sig")

    summary = pd.Series(
        {
            "selected_before": int(len(selected)),
            "curated_kept_isotherms": int(len(curated_selected)),
            "curated_rejected_isotherms": int(len(rejected)),
            "points_before": int(len(points)),
            "curated_kept_points": int(len(curated_points)),
            "manual_reject_entries": int(len(manual_rejects)),
        }
    )
    summary.to_csv(args.selected_dir / "curation_summary.csv", header=["value"], encoding="utf-8-sig")
    print(summary.to_string())
    print(f"Wrote curated points: {args.selected_dir / 'curated_selected_representative_points.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
