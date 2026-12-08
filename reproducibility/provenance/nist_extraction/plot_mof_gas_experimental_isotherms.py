#!/usr/bin/env python
"""Plot matched NIST experimental isotherms grouped by CIF material and gas.

Each output figure overlays all experimental isotherms for one (CIF, gas) pair.
The script also writes an HTML index and a CSV with rough disagreement metrics
to help prioritize manual review.
"""

from __future__ import annotations

import argparse
import html
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_POINTS = Path(r"E:\raspadata\totalset_all\nist_isodb_results\matched_isotherm_points.csv")
DEFAULT_OUT = Path(r"E:\raspadata\totalset_all\nist_isodb_results\per_mof_gas_plots")

GAS_MOLAR_MASS_G_MOL = {
    "Ar": 39.948,
    "CF4": 88.0043,
    "CO2": 44.0095,
    "H2": 2.01588,
    "N2": 28.0134,
    "O2": 31.9988,
    "n-butane": 58.1222,
    "butane": 58.1222,
    "cyclopentane": 70.1329,
    "ethanol": 46.0684,
    "isobutane": 58.1222,
    "propane": 44.0956,
}


def slug(value: object, limit: int = 120) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip())
    text = re.sub(r"_+", "_", text).strip("._")
    return (text or "unknown")[:limit]


def normalize_gas(gas: object) -> str:
    text = str(gas or "").strip()
    if text.lower() in {"n-butane", "normal butane"}:
        return "n-butane"
    if text.lower() in {"2-methylpropane", "i-butane"}:
        return "isobutane"
    return text


def add_training_qc_columns(df: pd.DataFrame, max_mass_kgkg: float) -> pd.DataFrame:
    out = df.copy()
    out["gas_norm"] = out["gas"].map(normalize_gas)
    mm = out["gas_norm"].map(GAS_MOLAR_MASS_G_MOL)
    out["mass_loading_kg_kg"] = pd.to_numeric(out["adsorption_mol_kg"], errors="coerce") * mm / 1000.0
    out["training_qc_pass"] = (
        pd.to_numeric(out["pressure_bar"], errors="coerce").gt(0)
        & pd.to_numeric(out["adsorption_mol_kg"], errors="coerce").ge(0)
        & pd.to_numeric(out["temperature_K"], errors="coerce").between(50, 500)
        & out["pressure_conversion_status"].eq("ok")
        & out["adsorption_conversion_status"].eq("ok")
        & out["mass_loading_kg_kg"].le(max_mass_kgkg)
    )
    return out


def disagreement_metric(group: pd.DataFrame) -> dict[str, float | int | str]:
    """Estimate same-material/gas disagreement at near-identical T/P bins."""
    g = group[group["training_qc_pass"]].copy()
    if g.empty:
        return {"overlap_bins": 0, "median_rel_spread": np.nan, "max_rel_spread": np.nan}
    g["temp_bin_K"] = g["temperature_K"].round(0)
    g["logp_bin"] = np.log10(g["pressure_bar"]).round(2)
    spreads = []
    for _, b in g.groupby(["temp_bin_K", "logp_bin"]):
        if b["nist_isotherm_basename"].nunique() < 2:
            continue
        vals = b["adsorption_mol_kg"].astype(float).to_numpy()
        med = np.nanmedian(vals)
        if med <= 0 or not np.isfinite(med):
            continue
        spreads.append((np.nanmax(vals) - np.nanmin(vals)) / med)
    if not spreads:
        return {"overlap_bins": 0, "median_rel_spread": np.nan, "max_rel_spread": np.nan}
    return {
        "overlap_bins": int(len(spreads)),
        "median_rel_spread": float(np.nanmedian(spreads)),
        "max_rel_spread": float(np.nanmax(spreads)),
    }


def plot_group(group: pd.DataFrame, out_png: Path, include_failed_qc: bool) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=160)
    material = str(group["nist_material_name"].dropna().iloc[0]) if group["nist_material_name"].notna().any() else ""
    cif = str(group["cif_file"].dropna().iloc[0])
    gas = str(group["gas"].dropna().iloc[0])
    hk = str(group["nist_material_hashkey"].dropna().iloc[0]) if group["nist_material_hashkey"].notna().any() else ""
    n_iso = group["nist_isotherm_basename"].nunique()
    passed = int(group["training_qc_pass"].sum())

    plotted = 0
    for iso_name, iso in group.groupby("nist_isotherm_basename", sort=True):
        iso = iso.sort_values("pressure_bar")
        ok = iso["training_qc_pass"].all()
        if (not include_failed_qc) and not ok:
            continue
        style = "-" if ok else "--"
        alpha = 0.88 if ok else 0.35
        marker = "o" if ok else "x"
        temp = iso["temperature_K"].dropna()
        temp_label = f"{float(temp.iloc[0]):g} K" if len(temp) else "? K"
        doi = str(iso["experimental_doi"].dropna().iloc[0]) if iso["experimental_doi"].notna().any() else "no DOI"
        basis = str(iso["adsorption_basis"].dropna().iloc[0]) if iso["adsorption_basis"].notna().any() else "basis?"
        label = f"{temp_label} | {doi} | {basis}"
        ax.plot(
            iso["pressure_bar"],
            iso["adsorption_mol_kg"],
            linestyle=style,
            marker=marker,
            markersize=3.2,
            linewidth=1.25,
            alpha=alpha,
            label=label,
        )
        plotted += 1

    ax.set_xscale("log")
    ax.set_xlabel("Pressure (bar, log scale)")
    ax.set_ylabel("Adsorption (mol/kg)")
    ax.set_title(f"{cif} | {material} | {gas}\n{n_iso} isotherms, {len(group)} points, {passed} training-QC-pass points")
    ax.grid(True, which="both", alpha=0.22)
    if hk:
        ax.text(0.01, 0.01, hk, transform=ax.transAxes, fontsize=7, color="#555")
    if plotted:
        ax.legend(fontsize=6.5, loc="best", frameon=True, framealpha=0.88, ncol=1)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def build_index(rows: list[dict[str, object]], out_dir: Path) -> None:
    rows_sorted = sorted(
        rows,
        key=lambda r: (
            -1 if pd.isna(r["max_rel_spread"]) else -float(r["max_rel_spread"]),
            str(r["cif_file"]),
            str(r["gas"]),
        ),
    )
    body = []
    for r in rows_sorted:
        rel = "" if pd.isna(r["max_rel_spread"]) else f"{float(r['max_rel_spread']):.2f}"
        med = "" if pd.isna(r["median_rel_spread"]) else f"{float(r['median_rel_spread']):.2f}"
        body.append(
            "<tr>"
            f"<td><a href='{html.escape(str(r['png']))}'>{html.escape(str(r['cif_file']))}</a></td>"
            f"<td>{html.escape(str(r['gas']))}</td>"
            f"<td>{r['isotherms']}</td><td>{r['points']}</td><td>{r['qc_pass_points']}</td>"
            f"<td>{r['overlap_bins']}</td><td>{med}</td><td>{rel}</td>"
            f"<td>{html.escape(str(r['material_name']))}</td>"
            "</tr>"
        )
    text = f"""<!doctype html>
<meta charset="utf-8">
<title>NIST per-MOF gas isotherm plots</title>
<style>
body{{font-family:Arial,sans-serif;margin:24px;}}
table{{border-collapse:collapse;width:100%;font-size:13px;}}
th,td{{border:1px solid #ddd;padding:6px;vertical-align:top;}}
th{{background:#f3f4f6;position:sticky;top:0;}}
</style>
<h1>NIST per-MOF gas isotherm plots</h1>
<p>Sorted by rough same-temperature/same-pressure relative spread. Dashed curves failed training QC but are shown if requested.</p>
<table>
<thead><tr><th>CIF plot</th><th>Gas</th><th>Isotherms</th><th>Points</th><th>QC pass</th><th>Overlap bins</th><th>Median rel spread</th><th>Max rel spread</th><th>Material name</th></tr></thead>
<tbody>
{''.join(body)}
</tbody></table>
"""
    (out_dir / "index.html").write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS, help="matched_isotherm_points.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output plot directory")
    parser.add_argument("--gas", action="append", help="only plot selected gas; repeatable")
    parser.add_argument("--cif", action="append", help="only plot selected CIF filename/base substring; repeatable")
    parser.add_argument("--min-isotherms", type=int, default=1)
    parser.add_argument("--include-failed-qc", action="store_true", help="draw curves that fail training QC as dashed/faint")
    parser.add_argument("--max-mass-kgkg", type=float, default=3.0)
    parser.add_argument("--top", type=int, default=0, help="plot only top N groups after filtering, 0 means all")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.points, low_memory=False)
    for col in ["pressure_bar", "adsorption_mol_kg", "temperature_K"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = add_training_qc_columns(df, args.max_mass_kgkg)
    df = df[df["pressure_bar"].gt(0) & df["adsorption_mol_kg"].ge(0)].copy()
    if args.gas:
        wanted = {normalize_gas(g).lower() for g in args.gas}
        df = df[df["gas"].map(normalize_gas).str.lower().isin(wanted)]
    if args.cif:
        pats = [c.lower() for c in args.cif]
        df = df[df["cif_file"].astype(str).str.lower().map(lambda x: any(p in x for p in pats))]

    summaries = []
    for (cif, gas), group in df.groupby(["cif_file", "gas"], sort=True):
        n_iso = group["nist_isotherm_basename"].nunique()
        if n_iso < args.min_isotherms:
            continue
        metrics = disagreement_metric(group)
        summaries.append(
            {
                "cif_file": cif,
                "gas": gas,
                "material_name": group["nist_material_name"].dropna().iloc[0] if group["nist_material_name"].notna().any() else "",
                "isotherms": int(n_iso),
                "points": int(len(group)),
                "qc_pass_points": int(group["training_qc_pass"].sum()),
                **metrics,
            }
        )
    if args.top and len(summaries) > args.top:
        summaries = sorted(
            summaries,
            key=lambda r: -math.inf if pd.isna(r["max_rel_spread"]) else -float(r["max_rel_spread"]),
        )[: args.top]

    rows = []
    summary_keys = {(r["cif_file"], r["gas"]) for r in summaries}
    for (cif, gas), group in df.groupby(["cif_file", "gas"], sort=True):
        if (cif, gas) not in summary_keys:
            continue
        png = f"{slug(cif)}__{slug(gas)}.png"
        plot_group(group, args.out / png, args.include_failed_qc)
        rec = next(r for r in summaries if r["cif_file"] == cif and r["gas"] == gas)
        rec = {**rec, "png": png}
        rows.append(rec)

    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "plot_summary.csv", index=False)
    build_index(rows, args.out)
    print(f"Wrote {len(rows)} plots to {args.out}")
    print(f"Index: {args.out / 'index.html'}")
    print(f"Summary: {args.out / 'plot_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

