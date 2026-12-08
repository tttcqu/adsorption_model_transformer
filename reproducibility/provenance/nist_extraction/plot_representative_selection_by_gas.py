#!/usr/bin/env python
"""Plot representative-isotherm selection, organized as one folder per gas."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_POINTS = Path(r"E:\raspadata\totalset_all\nist_isodb_results\matched_isotherm_points.csv")
DEFAULT_SELECTED = Path(r"E:\raspadata\totalset_all\nist_isodb_results\representative_isotherms\selected_representative_isotherms.csv")
DEFAULT_CANDIDATES = Path(r"E:\raspadata\totalset_all\nist_isodb_results\representative_isotherms\candidate_isotherm_scores.csv")
DEFAULT_OUT = Path(r"E:\raspadata\totalset_all\nist_isodb_results\representative_isotherm_plots_by_gas")


def slug(value: object, limit: int = 140) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip())
    text = re.sub(r"_+", "_", text).strip("._")
    return (text or "unknown")[:limit]


def short_reason(text: object, max_len: int = 155) -> str:
    s = str(text or "")
    parts = [p.strip() for p in s.split(";") if p.strip()]
    preferred = []
    for key in ["monotonicity check passed", "usable points", "pressure coverage", "median deviation", "reject"]:
        preferred.extend([p for p in parts if key in p and p not in preferred])
    if not preferred:
        preferred = parts[:3]
    out = "; ".join(preferred[:4])
    return out[:max_len] + ("..." if len(out) > max_len else "")


def plot_one(group: pd.DataFrame, selected_row: pd.Series, candidates: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=160)
    selected_iso = str(selected_row["nist_isotherm_basename"])
    has_positive_pressure = pd.to_numeric(group["pressure_bar"], errors="coerce").gt(0).any()
    plotted_positive_pressure = False

    # Plot all candidates in gray, with rejected/problematic curves dashed.
    for iso, iso_df in group.groupby("nist_isotherm_basename", sort=True):
        iso_df = iso_df.sort_values("pressure_bar")
        if has_positive_pressure:
            iso_df = iso_df[iso_df["pressure_bar"].gt(0)]
        if iso_df.empty:
            continue
        plotted_positive_pressure = plotted_positive_pressure or iso_df["pressure_bar"].gt(0).any()
        cand = candidates[candidates["nist_isotherm_basename"].astype(str).eq(str(iso))]
        bad = False
        if len(cand):
            bad = bool(cand["hard_point_qc_fail"].iloc[0]) or bool(cand["shape_qc_fail"].iloc[0])
        ax.plot(
            iso_df["pressure_bar"],
            iso_df["adsorption_mol_kg"],
            color="#9ca3af",
            alpha=0.30 if bad else 0.48,
            linewidth=0.85,
            linestyle="--" if bad else "-",
            marker=".",
            markersize=2.4,
            zorder=1,
        )

    # Highlight selected representative.
    chosen = group[group["nist_isotherm_basename"].astype(str).eq(selected_iso)].sort_values("pressure_bar")
    if has_positive_pressure:
        chosen = chosen[chosen["pressure_bar"].gt(0)]
    plotted_positive_pressure = plotted_positive_pressure or chosen["pressure_bar"].gt(0).any()
    ax.plot(
        chosen["pressure_bar"],
        chosen["adsorption_mol_kg"],
        color="#dc2626",
        linewidth=2.4,
        marker="o",
        markersize=4.0,
        label="selected representative",
        zorder=5,
    )

    # Mark selected points that are not conversion-valid if present.
    if {"pressure_conversion_status", "adsorption_conversion_status"}.issubset(chosen.columns):
        bad_points = chosen[
            chosen["pressure_conversion_status"].ne("ok")
            | chosen["adsorption_conversion_status"].ne("ok")
            | chosen["pressure_bar"].le(0)
            | chosen["adsorption_mol_kg"].lt(0)
        ]
        if len(bad_points):
            ax.scatter(
                bad_points["pressure_bar"],
                bad_points["adsorption_mol_kg"],
                s=42,
                marker="x",
                color="#111827",
                label="selected point flagged",
                zorder=6,
            )

    if plotted_positive_pressure:
        ax.set_xscale("symlog", linthresh=1e-8)
        ax.set_xlabel("Pressure (bar, symlog scale)")
    else:
        ax.set_xlabel("Pressure (bar; no positive pressure values available)")
    ax.set_ylabel("Adsorption (mol/kg)")
    ax.grid(True, which="both", alpha=0.22)
    decision = str(selected_row["auto_decision"])
    title_color = "#111827" if decision == "selected_representative" else "#991b1b"
    title = (
        f"{selected_row['cif_file']} | {selected_row['nist_material_name']} | {selected_row['gas']}\n"
        f"selected: {selected_iso} | T={selected_row['temperature_K']:g} K | score={selected_row['representative_score']:.1f} | {decision}"
    )
    ax.set_title(title, color=title_color, fontsize=10)
    reason = short_reason(selected_row.get("selection_reasons", ""))
    ax.text(
        0.01,
        0.01,
        reason,
        transform=ax.transAxes,
        fontsize=7.3,
        color="#374151",
        va="bottom",
        ha="left",
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#d1d5db", "pad": 3},
    )
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def write_index(rows: list[dict[str, object]], out_dir: Path) -> None:
    by_gas: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_gas.setdefault(str(row["gas"]), []).append(row)

    links = []
    for gas in sorted(by_gas):
        gas_rows = sorted(by_gas[gas], key=lambda r: (str(r["decision"]) != "best_available_but_manual_review_required", str(r["cif_file"])))
        links.append(f"<h2>{html.escape(gas)}</h2><table><tr><th>Plot</th><th>Decision</th><th>Score</th><th>Selected</th><th>Reason</th></tr>")
        for r in gas_rows:
            links.append(
                "<tr>"
                f"<td><a href='{html.escape(str(r['relpath']))}'>{html.escape(str(r['cif_file']))}</a></td>"
                f"<td>{html.escape(str(r['decision']))}</td>"
                f"<td>{float(r['score']):.1f}</td>"
                f"<td>{html.escape(str(r['selected_iso']))}</td>"
                f"<td>{html.escape(str(r['reason']))}</td>"
                "</tr>"
            )
        links.append("</table>")
    page = """<!doctype html>
<meta charset="utf-8">
<title>Representative isotherm selection by gas</title>
<style>
body{font-family:Arial,sans-serif;margin:24px;}
table{border-collapse:collapse;width:100%;font-size:13px;margin-bottom:28px;}
th,td{border:1px solid #ddd;padding:6px;vertical-align:top;}
th{background:#f3f4f6;}
a{color:#1d4ed8;}
</style>
<h1>Representative isotherm selection by gas</h1>
<p>Gray curves are candidates. Red curve is the automatically selected representative. Dashed gray curves have hard/shape QC flags.</p>
""" + "\n".join(links)
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--selected", type=Path, default=DEFAULT_SELECTED)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--gas", action="append", help="only plot selected gas; repeatable")
    parser.add_argument("--only-review", action="store_true", help="plot only selections requiring manual review")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    points = pd.read_csv(args.points, low_memory=False)
    selected = pd.read_csv(args.selected, low_memory=False)
    candidates = pd.read_csv(args.candidates, low_memory=False)
    for col in ["pressure_bar", "adsorption_mol_kg", "temperature_K"]:
        points[col] = pd.to_numeric(points[col], errors="coerce")
    if args.gas:
        wanted = {g.lower() for g in args.gas}
        selected = selected[selected["gas"].astype(str).str.lower().isin(wanted)].copy()
        points = points[points["gas"].astype(str).str.lower().isin(wanted)].copy()
    if args.only_review:
        selected = selected[selected["auto_decision"].ne("selected_representative")].copy()

    rows = []
    for row in selected.itertuples(index=False):
        gas = str(row.gas)
        gas_dir = args.out / slug(gas)
        gas_dir.mkdir(exist_ok=True)
        cif = str(row.cif_file)
        group = points[(points["cif_file"].astype(str).eq(cif)) & (points["gas"].astype(str).eq(gas))].copy()
        if group.empty:
            continue
        out_png = gas_dir / f"{slug(cif)}__{slug(row.nist_material_name)}.png"
        row_series = pd.Series(row._asdict())
        plot_one(group, row_series, candidates, out_png)
        rel = out_png.relative_to(args.out).as_posix()
        rows.append(
            {
                "gas": gas,
                "cif_file": cif,
                "decision": row.auto_decision,
                "score": row.representative_score,
                "selected_iso": row.nist_isotherm_basename,
                "reason": short_reason(row.selection_reasons),
                "relpath": rel,
            }
        )

    pd.DataFrame(rows).to_csv(args.out / "plot_index.csv", index=False, encoding="utf-8-sig")
    write_index(rows, args.out)
    print(f"Wrote {len(rows)} plots under {args.out}")
    print(f"Index: {args.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
