#!/usr/bin/env python
"""Remove simulated rows for MOFs that have matched experimental NIST data.

This script does not modify the input file. It writes:
  1. a filtered CSV without the matched experimental MOF structures
  2. an audit CSV containing the removed rows

Example:
  python remove_raspa_rows_for_experimental_mofs.py ^
    --input path\\to\\raspa_points.csv ^
    --mof-column framework ^
    --output path\\to\\raspa_without_experimental_mofs.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


DEFAULT_EXPERIMENTAL_CIFS = Path(r"E:\raspadata\totalset_all\nist_isodb_results\experimental_matched_cif_list_144.csv")


def norm_id(value: object) -> str:
    text = str(value or "").strip()
    text = Path(text).stem
    text = re.sub(r"(?i)(_clean|_manual|_freeonly|_iononly|_asr)$", "", text)
    text = re.sub(r"[^A-Za-z0-9]+", "", text).upper()
    return text


def load_experimental_ids(path: Path) -> set[str]:
    df = pd.read_csv(path)
    ids: set[str] = set()
    for col in ["cif_file", "database_id", "csd_refcode", "cod_id"]:
        if col in df.columns:
            ids.update(norm_id(v) for v in df[col].dropna())
    if "cif_path" in df.columns:
        ids.update(norm_id(Path(str(v)).name) for v in df["cif_path"].dropna())
    return {x for x in ids if x}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Input RASPA/simulated CSV file.")
    ap.add_argument("--mof-column", required=True, help="Column containing framework/MOF/CIF identifier.")
    ap.add_argument("--output", required=True, help="Filtered CSV output path.")
    ap.add_argument("--experimental-cifs", default=str(DEFAULT_EXPERIMENTAL_CIFS), help="experimental_matched_cif_list_144.csv path.")
    ap.add_argument("--audit-output", default="", help="Removed-row audit CSV. Defaults to output name + .removed.csv")
    args = ap.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    audit_path = Path(args.audit_output) if args.audit_output else output_path.with_suffix(output_path.suffix + ".removed.csv")

    exp_ids = load_experimental_ids(Path(args.experimental_cifs))
    df = pd.read_csv(input_path)
    if args.mof_column not in df.columns:
        raise SystemExit(f"Column not found: {args.mof_column}. Available columns: {list(df.columns)}")

    row_ids = df[args.mof_column].map(norm_id)
    remove_mask = row_ids.isin(exp_ids)
    removed = df.loc[remove_mask].copy()
    kept = df.loc[~remove_mask].copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(output_path, index=False, encoding="utf-8-sig")
    removed.to_csv(audit_path, index=False, encoding="utf-8-sig")

    print("experimental MOF ids:", len(exp_ids))
    print("input rows:", len(df))
    print("removed simulated rows:", len(removed))
    print("kept rows:", len(kept))
    print("filtered output:", output_path)
    print("removed audit:", audit_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
