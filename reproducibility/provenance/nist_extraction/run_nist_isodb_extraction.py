#!/usr/bin/env python
"""Extract and match experimental NIST-ISODB isotherms to local CIF files.

The parser is intentionally defensive: NIST-ISODB JSON records have evolved
over time, so values are discovered by key aliases and nested scans instead of
assuming one rigid schema.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
import sys
from difflib import SequenceMatcher
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml
from tqdm import tqdm

try:
    from rapidfuzz import fuzz
except Exception:  # pragma: no cover
    class _FuzzFallback:
        @staticmethod
        def token_set_ratio(a: str, b: str) -> float:
            aset, bset = set(a.split()), set(b.split())
            common = " ".join(sorted(aset & bset))
            candidates = [" ".join(sorted(aset)), " ".join(sorted(bset))]
            if common:
                candidates.extend([common + " " + c for c in candidates])
            return max(SequenceMatcher(None, a, c).ratio() for c in candidates) * 100.0

    fuzz = _FuzzFallback()

try:
    from pymatgen.core import Structure
except Exception:  # pragma: no cover
    Structure = None


TARGET_GASES = {
    "Ar": {
        "inchikeys": {"XKRFYHLGVUSROY-UHFFFAOYSA-N"},
        "formulas": {"Ar"},
        "aliases": {"argon", "ar"},
        "molar_mass_g_mol": 39.948,
    },
    "CF4": {
        "inchikeys": {"TXEYQDLBPFQVAA-UHFFFAOYSA-N"},
        "formulas": {"CF4"},
        "aliases": {"carbon tetrafluoride", "tetrafluoromethane", "cf4", "r14", "freon 14"},
        "molar_mass_g_mol": 88.0043,
    },
    "CO2": {
        "inchikeys": {"CURLTUGMZLYLDI-UHFFFAOYSA-N"},
        "formulas": {"CO2"},
        "aliases": {"carbon dioxide", "co2", "carbonic acid gas"},
        "molar_mass_g_mol": 44.0095,
    },
    "H2": {
        "inchikeys": {"UFHFLCQGNIYNRP-UHFFFAOYSA-N"},
        "formulas": {"H2"},
        "aliases": {"hydrogen", "h2"},
        "molar_mass_g_mol": 2.01588,
    },
    "N2": {
        "inchikeys": {"IJGRMHOSHXDMSA-UHFFFAOYSA-N"},
        "formulas": {"N2"},
        "aliases": {"nitrogen", "n2"},
        "molar_mass_g_mol": 28.0134,
    },
    "O2": {
        "inchikeys": {"MYMOFIZGZYHOMD-UHFFFAOYSA-N"},
        "formulas": {"O2"},
        "aliases": {"oxygen", "o2"},
        "molar_mass_g_mol": 31.9988,
    },
    "n-butane": {
        "inchikeys": {"IJDNQMDRQITEOD-UHFFFAOYSA-N"},
        "formulas": {"C4H10"},
        "aliases": {"n-butane", "butane", "normal butane", "butan"},
        "molar_mass_g_mol": 58.1222,
    },
    "cyclopentane": {
        "inchikeys": {"RGSFGYAAUTVSQA-UHFFFAOYSA-N"},
        "formulas": {"C5H10"},
        "aliases": {"cyclopentane"},
        "molar_mass_g_mol": 70.1329,
    },
    "ethanol": {
        "inchikeys": {"LFQSCWFLJHTTHZ-UHFFFAOYSA-N"},
        "formulas": {"C2H6O", "C2H5OH"},
        "aliases": {"ethanol", "ethyl alcohol", "alcohol"},
        "molar_mass_g_mol": 46.0684,
    },
    "isobutane": {
        "inchikeys": {"NNPPMTNAJDCUHE-UHFFFAOYSA-N"},
        "formulas": {"C4H10"},
        "aliases": {"isobutane", "2-methylpropane", "i-butane", "methylpropane"},
        "molar_mass_g_mol": 58.1222,
    },
    "propane": {
        "inchikeys": {"ATUOYWHBWRKTHZ-UHFFFAOYSA-N"},
        "formulas": {"C3H8"},
        "aliases": {"propane"},
        "molar_mass_g_mol": 44.0956,
    },
}

SIMULATION_MARKERS = {
    "simulation", "simulated", "molecular simulation", "gcmc", "grand canonical",
    "model", "fitting", "fit", "iast", "prediction", "predicted", "calculated",
}

CIF_KEYS = {
    "csd": [r"_database_code_CSD\s+(\S+)", r"_chemical_identifier_CSD\s+(\S+)"],
    "cod": [r"_cod_database_code\s+(\S+)", r"_database_code_COD\s+(\S+)"],
    "doi": [r"_journal_paper_doi\s+(\S+)", r"_publ_section_references.*?(10\.\S+)"],
}


def norm_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def norm_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", norm_text(value).lower())


def normalize_doi(value: Any) -> str:
    text = norm_text(value).strip("\"'<>.,; ")
    m = re.search(r"10\.\d{4,9}/\S+", text, flags=re.I)
    return m.group(0).rstrip(".,;") if m else ""


def normalize_refcode(value: Any) -> str:
    text = norm_text(value).upper().strip("\"' ;,")
    m = re.match(r"([A-Z]{6,8})(?:\d{2})?$", text)
    return m.group(1) if m else text


def refcode_from_filename(value: Any) -> str:
    stem = Path(str(value)).stem.upper()
    stem = re.sub(r"(_CLEAN|_P[0-9]+|_FREEONLY|_IONONLY|_ASR)$", "", stem)
    m = re.match(r"^([A-Z]{6,8})(?:[_\-.].*)?$", stem)
    return normalize_refcode(m.group(1)) if m else ""


def normalize_formula(value: Any) -> str:
    text = norm_text(value).replace(" ", "")
    text = re.sub(r"[\[\]\(\)]", "", text)
    return text


def stable_hash(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def nested_values(obj: Any, key_regex: str) -> list[Any]:
    out = []
    pat = re.compile(key_regex, re.I)
    if isinstance(obj, dict):
        for k, v in obj.items():
            if pat.search(str(k)):
                out.append(v)
            out.extend(nested_values(v, key_regex))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(nested_values(v, key_regex))
    return out


def first_nested(obj: Any, patterns: Iterable[str]) -> Any:
    for pat in patterns:
        vals = nested_values(obj, pat)
        for v in vals:
            if v not in (None, "", [], {}):
                return v
    return ""


def flatten_strings(obj: Any) -> list[str]:
    vals: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            vals.append(str(k))
            vals.extend(flatten_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            vals.extend(flatten_strings(v))
    elif obj is not None:
        vals.append(str(obj))
    return vals


def read_text(path: Path, limit: int | None = None) -> str:
    data = path.read_bytes()
    if limit:
        data = data[:limit]
    for enc in ("utf-8", "latin-1"):
        try:
            return data.decode(enc, errors="replace")
        except Exception:
            pass
    return data.decode("utf-8", errors="replace")


def extract_regex_any(text: str, patterns: list[str]) -> str:
    for pat in patterns:
        m = re.search(pat, text, flags=re.I | re.S)
        if m:
            return m.group(1).strip("\"' ;")
    return ""


def parse_cif(path: Path) -> dict[str, Any]:
    row = {
        "cif_path": str(path.resolve()),
        "cif_file": path.name,
        "cif_stem": path.stem,
        "database_id": "",
        "csd_refcode": "",
        "cod_id": "",
        "structure_doi": "",
        "chemical_formula": "",
        "space_group": "",
        "a": "", "b": "", "c": "", "alpha": "", "beta": "", "gamma": "",
        "cell_volume_a3": "",
        "atom_composition": "",
        "cif_sha1": "",
        "parse_status": "ok",
        "parse_error": "",
    }
    try:
        row["cif_sha1"] = stable_hash(path)
        text = read_text(path, limit=512_000)
        row["csd_refcode"] = normalize_refcode(extract_regex_any(text, CIF_KEYS["csd"]))
        row["csd_refcode"] = row["csd_refcode"] or refcode_from_filename(path.name)
        row["cod_id"] = extract_regex_any(text, CIF_KEYS["cod"])
        row["structure_doi"] = normalize_doi(extract_regex_any(text, CIF_KEYS["doi"]))
        row["database_id"] = row["csd_refcode"] or row["cod_id"] or path.stem
        row["chemical_formula"] = extract_regex_any(text, [
            r"_chemical_formula_sum\s+('.*?'|\".*?\"|\S+)",
            r"_chemical_formula_structural\s+('.*?'|\".*?\"|\S+)",
        ]).strip("\"'")
        row["space_group"] = extract_regex_any(text, [
            r"_space_group_name_H-M_alt\s+('.*?'|\".*?\"|\S+)",
            r"_symmetry_space_group_name_H-M\s+('.*?'|\".*?\"|\S+)",
        ]).strip("\"'")
        for key, tag in [
            ("a", "_cell_length_a"), ("b", "_cell_length_b"), ("c", "_cell_length_c"),
            ("alpha", "_cell_angle_alpha"), ("beta", "_cell_angle_beta"), ("gamma", "_cell_angle_gamma"),
            ("cell_volume_a3", "_cell_volume"),
        ]:
            row[key] = extract_regex_any(text, [rf"{tag}\s+([0-9.+\-Ee()]+)"]).split("(")[0]
        if Structure is not None:
            try:
                s = Structure.from_file(str(path))
                row["chemical_formula"] = row["chemical_formula"] or s.composition.reduced_formula
                row["atom_composition"] = s.composition.as_dict()
                row["a"] = row["a"] or f"{s.lattice.a:.6g}"
                row["b"] = row["b"] or f"{s.lattice.b:.6g}"
                row["c"] = row["c"] or f"{s.lattice.c:.6g}"
                row["alpha"] = row["alpha"] or f"{s.lattice.alpha:.6g}"
                row["beta"] = row["beta"] or f"{s.lattice.beta:.6g}"
                row["gamma"] = row["gamma"] or f"{s.lattice.gamma:.6g}"
                row["cell_volume_a3"] = row["cell_volume_a3"] or f"{s.lattice.volume:.6g}"
            except Exception as exc:
                row["parse_status"] = "partial"
                row["parse_error"] = f"pymatgen: {exc}"
    except Exception as exc:
        row["parse_status"] = "failed"
        row["parse_error"] = str(exc)
    return row


def find_json_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*.json") if p.is_file()]


def discover_ongari_tables(root: Path | None) -> list[Path]:
    if not root or not root.exists():
        return []
    return [p for p in root.rglob("*") if p.suffix.lower() in {".csv", ".tsv", ".xlsx", ".yml", ".yaml"}]


def add_ongari_record(index: dict[str, list[dict[str, str]]], keys: Iterable[Any], payload: dict[str, Any]) -> None:
    clean_payload = {str(k): json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v) for k, v in payload.items()}
    for key in keys:
        nk = norm_key(key)
        if nk:
            index[nk].append(clean_payload)


def load_ongari_index(root: Path | None, logger: logging.Logger) -> dict[str, list[dict[str, str]]]:
    index: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path in discover_ongari_tables(root):
        if path.suffix.lower() in {".yml", ".yaml"}:
            try:
                data = yaml.safe_load(read_text(path)) or {}
            except Exception as exc:
                logger.warning("Could not read Ongari YAML %s: %s", path, exc)
                continue
            if isinstance(data, dict):
                for material_name, rec in data.items():
                    if not isinstance(rec, dict):
                        continue
                    isotherms = rec.get("isotherms") or {}
                    structures = rec.get("structures") or {}
                    payload = {
                        "ongari_source": str(path.resolve()),
                        "material_name": material_name,
                        "isotherms": isotherms,
                        "structures": structures,
                    }
                    keys = [material_name]
                    if isinstance(isotherms, dict):
                        keys.extend(isotherms.keys())
                    if isinstance(structures, dict):
                        keys.extend(structures.keys())
                    add_ongari_record(index, keys, payload)
            continue
        try:
            if path.suffix.lower() == ".xlsx":
                df = pd.read_excel(path)
            else:
                df = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else None, engine="python")
        except Exception as exc:
            logger.warning("Could not read Ongari table %s: %s", path, exc)
            continue
        cols = {c.lower(): c for c in df.columns}
        for _, rec in df.fillna("").iterrows():
            values = {str(k): str(v) for k, v in rec.to_dict().items()}
            key_materials = []
            for c in df.columns:
                lc = str(c).lower()
                if any(tok in lc for tok in ["hash", "isodb", "adsorbent", "name", "csd", "refcode"]):
                    key_materials.append(str(rec[c]))
            payload = {"ongari_source": str(path.resolve()), **values}
            for v in key_materials:
                add_ongari_record(index, [v], payload)
    logger.info("Loaded %d Ongari match keys from %s", len(index), root)
    return index


def identify_adsorbate(entry: dict[str, Any]) -> tuple[str, str]:
    inchis = {norm_text(v).upper() for v in flatten_strings(first_nested(entry, [r"inchi.?key"]))}
    formulas = {normalize_formula(v).upper() for v in flatten_strings(first_nested(entry, [r"formula"]))}
    names = {norm_text(v).lower() for v in flatten_strings(first_nested(entry, [r"name", r"adsorbate"]))}
    hay = " ".join(flatten_strings(entry)).lower()
    for gas, spec in TARGET_GASES.items():
        if inchis & {x.upper() for x in spec["inchikeys"]}:
            return gas, "inchikey"
    for gas, spec in TARGET_GASES.items():
        if formulas & {x.upper() for x in spec["formulas"]} and any(a in hay for a in spec["aliases"]):
            return gas, "formula+alias"
    for gas, spec in TARGET_GASES.items():
        if any(re.search(rf"\b{re.escape(a)}\b", hay) for a in spec["aliases"]):
            return gas, "alias"
    return "", ""


def get_adsorbates(data: dict[str, Any]) -> list[Any]:
    for pat in [r"adsorbates?$", r"components?$", r"species$"]:
        vals = nested_values(data, pat)
        for v in vals:
            if isinstance(v, list) and v:
                return v
    # Some NIST entries have a singular adsorbate dict.
    v = first_nested(data, [r"adsorbate$"])
    if isinstance(v, dict):
        return [v]
    return []


def is_experimental_single_component(data: dict[str, Any]) -> tuple[bool, str]:
    ads = get_adsorbates(data)
    if len(ads) != 1:
        return False, f"adsorbate_count={len(ads)}"
    text = " ".join(flatten_strings(data)).lower()
    if any(mark in text for mark in SIMULATION_MARKERS):
        # Accept when an explicit experimental method/source is present and simulation marker is only incidental.
        if not any(w in text for w in ["experiment", "experimental", "measured"]):
            return False, "simulation_or_model_marker"
    return True, "ok"


def extract_material(data: dict[str, Any]) -> dict[str, str]:
    adsorbent = first_nested(data, [r"adsorbent$", r"material$"])
    scope = adsorbent if isinstance(adsorbent, dict) else data
    name = first_nested(scope, [r"^name$", r"material.*name", r"adsorbent.*name"])
    return {
        "nist_material_name": norm_text(name),
        "nist_material_hashkey": norm_text(first_nested(scope, [r"hash.?key", r"hash$"])),
        "nist_material_aliases": "|".join(sorted(set(map(norm_text, flatten_strings(first_nested(scope, [r"alias", r"synonym"])))))),
        "nist_csd_refcode": normalize_refcode(first_nested(scope, [r"csd", r"refcode"])),
        "nist_cod_id": norm_text(first_nested(scope, [r"cod"])),
        "structure_doi": normalize_doi(first_nested(scope, [r"doi"])),
        "nist_formula": normalize_formula(first_nested(scope, [r"formula"])),
    }


def extract_isotherm_meta(data: dict[str, Any], path: Path) -> dict[str, str]:
    return {
        "nist_isotherm_file": str(path.resolve()),
        "nist_isotherm_basename": path.name,
        "experimental_doi": normalize_doi(first_nested(data, [r"article.*doi", r"publication.*doi", r"doi"])),
        "temperature": norm_text(first_nested(data, [r"temperature"])),
        "temperature_unit": norm_text(first_nested(data, [r"temperature.*unit", r"unit.*temperature"])) or "K",
        "pressure_unit": norm_text(first_nested(data, [r"pressure.*unit", r"unit.*pressure"])),
        "adsorption_unit": norm_text(first_nested(data, [r"adsorption.*unit", r"loading.*unit", r"amount.*unit"])),
        "adsorption_basis": classify_adsorption_basis(data),
        "pressure_basis": classify_pressure_basis(data),
    }


def classify_adsorption_basis(data: dict[str, Any]) -> str:
    text = " ".join(flatten_strings(data)).lower()
    if "excess" in text:
        return "excess"
    if "absolute" in text or "total adsorption" in text:
        return "absolute"
    return "unknown"


def classify_pressure_basis(data: dict[str, Any]) -> str:
    text = " ".join(flatten_strings(data)).lower()
    if "relative pressure" in text or "p/p" in text or "p0" in text:
        return "relative"
    if "absolute pressure" in text or "pressure" in text:
        return "absolute"
    return "unknown"


def candidate_point_lists(data: Any) -> list[list[dict[str, Any]]]:
    lists = []
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                keys = " ".join(str(kk).lower() for row in v for kk in row.keys())
                if "pressure" in keys and any(tok in keys for tok in ["adsorption", "loading", "amount", "uptake"]):
                    lists.append(v)
            lists.extend(candidate_point_lists(v))
    elif isinstance(data, list):
        for v in data:
            lists.extend(candidate_point_lists(v))
    return lists


def extract_points(data: dict[str, Any]) -> list[dict[str, Any]]:
    lists = candidate_point_lists(data)
    if not lists:
        return []
    return max(lists, key=len)


def get_value_by_alias(row: dict[str, Any], aliases: list[str]) -> tuple[Any, str]:
    for k, v in row.items():
        lk = str(k).lower()
        if any(a in lk for a in aliases):
            return v, str(k)
    return "", ""


def to_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?", str(value))
    return float(m.group(0)) if m else None


def convert_pressure(value: Any, unit: str, basis: str) -> tuple[float | None, str]:
    x = to_float(value)
    if x is None:
        return None, "no_numeric_pressure"
    u = norm_key(unit)
    if basis == "relative" or u in {"pp0", "relativepressure", "relative"}:
        return None, "relative_pressure_not_convertible_without_p0"
    factors = {
        "bar": 1.0, "bars": 1.0,
        "kpa": 0.01, "pa": 1e-5, "mpa": 10.0,
        "atm": 1.01325, "torr": 0.001333223684, "mmhg": 0.001333223684,
        "mbar": 0.001, "psi": 0.0689475729,
    }
    if u in factors:
        return x * factors[u], "ok"
    return None, f"unknown_pressure_unit={unit}"


def convert_loading(value: Any, unit: str, gas: str) -> tuple[float | None, str]:
    x = to_float(value)
    if x is None:
        return None, "no_numeric_loading"
    u = norm_key(unit)
    mm = TARGET_GASES[gas]["molar_mass_g_mol"]
    if u in {"molkg", "molkg1", "molekg"}:
        return x, "ok"
    if u in {"mmolg", "mmolg1"}:
        return x, "ok"  # 1 mmol/g == 1 mol/kg
    if u in {"molg", "molg1"}:
        return x * 1000.0, "ok"
    if u in {"mmolkg", "mmolkg1"}:
        return x / 1000.0, "ok"
    if u in {"cm3stpg", "cm3stpgram", "cm3stpg1", "ccstpg"}:
        return x / 22414.0 * 1000.0, "ok"
    if u in {"mlstpg", "mlstpg1"}:
        return x / 22414.0 * 1000.0, "ok"
    if u in {"mgg", "mgg1"}:
        return x / mm, "ok"
    if u in {"wt", "wtpercent", "masspercent"}:
        return (x / 100.0) * 1000.0 / mm, "ok"
    return None, f"unknown_adsorption_unit={unit}"


def convert_temperature(value: Any, unit: str) -> tuple[float | None, str]:
    x = to_float(value)
    if x is None:
        return None, "no_numeric_temperature"
    u = norm_key(unit) or "k"
    if u in {"k", "kelvin"}:
        return x, "ok"
    if u in {"c", "degc", "celsius", "centigrade"}:
        return x + 273.15, "ok"
    if u in {"f", "degf", "fahrenheit"}:
        return (x - 32.0) * 5.0 / 9.0 + 273.15, "ok"
    return None, f"unknown_temperature_unit={unit}"


def load_cif_inventory(cif_roots: list[Path], cache: Path, resume: bool, logger: logging.Logger) -> pd.DataFrame:
    if resume and cache.exists():
        logger.info("Using cached CIF inventory: %s", cache)
        return pd.read_csv(cache)
    paths = []
    for root in cif_roots:
        paths.extend(root.rglob("*.cif"))
    rows = [parse_cif(p) for p in tqdm(paths, desc="Parsing CIF", unit="file")]
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    return df


def build_cif_indexes(cifs: pd.DataFrame) -> dict[str, dict[str, list[int]]]:
    idx = {
        "csd": defaultdict(list),
        "cod": defaultdict(list),
        "doi": defaultdict(list),
        "name": defaultdict(list),
        "name_token": defaultdict(set),
        "formula": defaultdict(list),
    }
    for i, r in cifs.fillna("").iterrows():
        inferred_refcode = normalize_refcode(r.get("csd_refcode")) or refcode_from_filename(r.get("cif_file"))
        if inferred_refcode:
            idx["csd"][inferred_refcode].append(i)
        if r.get("cod_id"):
            idx["cod"][norm_key(r["cod_id"])].append(i)
        if r.get("structure_doi"):
            idx["doi"][normalize_doi(r["structure_doi"]).lower()].append(i)
        raw_stem = Path(str(r["cif_file"])).stem
        clean_stem = re.sub(r"(?i)(_clean|_freeonly|_iononly|_asr)$", "", raw_stem)
        for name_key in {norm_key(raw_stem), norm_key(clean_stem), norm_key(inferred_refcode)}:
            if name_key:
                idx["name"][name_key].append(i)
        for token in re.findall(r"[a-zA-Z0-9]{3,}", str(r.get("cif_stem", ""))):
            idx["name_token"][norm_key(token)].add(i)
        if r.get("chemical_formula"):
            idx["formula"][norm_key(normalize_formula(r["chemical_formula"]))].append(i)
    return idx


def match_material(mat: dict[str, str], meta: dict[str, str], cifs: pd.DataFrame, idx: dict[str, Any], ongari: dict[str, list[dict[str, str]]]) -> tuple[str, int | None, str]:
    evidence = []
    candidates: Counter[int] = Counter()
    for key, val, grade in [
        ("csd", normalize_refcode(mat.get("nist_csd_refcode")), "A"),
        ("cod", norm_key(mat.get("nist_cod_id")), "A"),
        ("doi", normalize_doi(mat.get("structure_doi")).lower(), "B"),
    ]:
        if val and val in idx[key]:
            for i in idx[key][val]:
                candidates[i] += 100 if grade == "A" else 60
            evidence.append(f"{key}={val}")
    iso_base = re.sub(r"(?i)\.json$", "", meta.get("nist_isotherm_basename", ""))
    ongari_keys = [
        mat.get("nist_material_hashkey"),
        mat.get("nist_material_name"),
        meta.get("nist_isotherm_basename"),
        iso_base,
    ]
    for nkey in [norm_key(k) for k in ongari_keys]:
        for rec in ongari.get(nkey, []):
            vals = " ".join(rec.values())
            structure_texts = [rec.get("structures", ""), vals]
            for code in re.findall(r"\b[A-Z]{6,8}(?:\d{2})?\b", " ".join(structure_texts).upper()):
                code = normalize_refcode(code)
                if code in idx["csd"]:
                    for i in idx["csd"][code]:
                        candidates[i] += 90
                    evidence.append(f"ongari_csd={code}")
    fkey = norm_key(mat.get("nist_formula"))
    if fkey and fkey in idx["formula"]:
        for i in idx["formula"][fkey]:
            candidates[i] += 20
        evidence.append(f"formula={mat.get('nist_formula')}")
    name_key = norm_key(mat.get("nist_material_name"))
    if name_key:
        weak_pool: set[int] = set(candidates)
        if name_key in idx["name"]:
            weak_pool.update(idx["name"][name_key])
        for token in re.findall(r"[a-zA-Z0-9]{4,}", mat.get("nist_material_name", "")):
            weak_pool.update(idx["name_token"].get(norm_key(token), set()))
            if len(weak_pool) > 500:
                break
        if weak_pool and len(weak_pool) <= 1000:
            for i in weak_pool:
                score = fuzz.token_set_ratio(name_key, norm_key(cifs.at[i, "cif_stem"]))
                if score >= 92:
                    candidates[i] += 30
                    evidence.append(f"name_similarity={score:.0f}")
    if not candidates:
        return "unmatched", None, "no candidate"
    best, score = candidates.most_common(1)[0]
    best_row = cifs.loc[best]
    if any(e.startswith(("csd=", "cod=", "ongari_csd=")) for e in evidence):
        grade = "A"
    elif score >= 60:
        grade = "B"
    else:
        grade = "C"
    if grade == "A":
        evidence.append("pore_volume_check=not_available")
    return grade, int(best), "; ".join(dict.fromkeys(evidence))


def process_nist(nist_root: Path, cifs: pd.DataFrame, outdir: Path, ongari: dict[str, list[dict[str, str]]], logger: logging.Logger) -> None:
    idx = build_cif_indexes(cifs)
    summary_rows, point_rows, review_rows, unmatched_rows = [], [], [], []
    gas_counter = defaultdict(lambda: {"materials": set(), "isotherms": 0, "points": 0})
    files = find_json_files(nist_root)
    logger.info("Found %d NIST JSON files", len(files))
    for path in tqdm(files, desc="Scanning NIST JSON", unit="file"):
        try:
            data = json.loads(read_text(path))
        except Exception as exc:
            review_rows.append({"review_reason": f"json_parse_error={exc}", "nist_isotherm_file": str(path.resolve())})
            continue
        ok, reason = is_experimental_single_component(data)
        if not ok:
            continue
        gas, gas_basis = identify_adsorbate(get_adsorbates(data)[0])
        if not gas:
            continue
        mat = extract_material(data)
        meta = extract_isotherm_meta(data, path)
        meta["gas"] = gas
        meta["gas_identification_basis"] = gas_basis
        temp_k, temp_status = convert_temperature(meta["temperature"], meta["temperature_unit"])
        meta["temperature_K"] = temp_k if temp_k is not None else ""
        meta["temperature_conversion_status"] = temp_status
        grade, cif_i, evidence = match_material(mat, meta, cifs, idx, ongari)
        cif = cifs.loc[cif_i].to_dict() if cif_i is not None else {}
        base = {**mat, **meta, "match_grade": grade, "match_evidence": evidence}
        for col in ["cif_path", "cif_file", "database_id", "csd_refcode", "cod_id", "chemical_formula", "space_group", "cell_volume_a3"]:
            base[col] = cif.get(col, "")
        points = extract_points(data)
        base["point_count"] = len(points)
        if grade == "unmatched":
            unmatched_rows.append(base)
        else:
            summary_rows.append(base)
            gas_counter[gas]["materials"].add(mat.get("nist_material_hashkey") or mat.get("nist_material_name"))
            gas_counter[gas]["isotherms"] += 1
            gas_counter[gas]["points"] += len(points)
        if grade in {"C", "unmatched"} or not points or temp_status != "ok":
            if grade in {"C", "unmatched"}:
                review_reason = "weak_or_unmatched_material"
            elif not points:
                review_reason = "no_points_found"
            else:
                review_reason = "temperature_review"
            review_rows.append({**base, "review_reason": review_reason})
        for j, p in enumerate(points):
            raw_p, p_key = get_value_by_alias(p, ["pressure", "p/p", "p0"])
            raw_q, q_key = get_value_by_alias(p, ["adsorption", "loading", "amount", "uptake", "total"])
            p_bar, p_status = convert_pressure(raw_p, meta["pressure_unit"], meta["pressure_basis"])
            q_molkg, q_status = convert_loading(raw_q, meta["adsorption_unit"], gas)
            prow = {
                **base,
                "point_index": j,
                "raw_pressure": raw_p,
                "raw_pressure_field": p_key,
                "raw_adsorption": raw_q,
                "raw_adsorption_field": q_key,
                "pressure_bar": p_bar if p_bar is not None else "",
                "adsorption_mol_kg": q_molkg if q_molkg is not None else "",
                "pressure_conversion_status": p_status,
                "adsorption_conversion_status": q_status,
            }
            if grade != "unmatched":
                point_rows.append(prow)
            if p_status != "ok" or q_status != "ok" or temp_status != "ok" or meta["adsorption_basis"] == "unknown" or meta["pressure_basis"] == "unknown":
                review_rows.append({**prow, "review_reason": "unit_or_basis_review"})
    pd.DataFrame(summary_rows).to_csv(outdir / "matched_isotherm_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(point_rows).to_csv(outdir / "matched_isotherm_points.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(review_rows).to_csv(outdir / "manual_review.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(unmatched_rows).to_csv(outdir / "unmatched_nist_materials.csv", index=False, encoding="utf-8-sig")
    stats = []
    for gas in TARGET_GASES:
        s = gas_counter[gas]
        stats.append({"gas": gas, "matched_material_count": len(s["materials"]), "matched_isotherm_count": s["isotherms"], "matched_point_count": s["points"]})
    pd.DataFrame(stats).to_csv(outdir / "gas_statistics.csv", index=False, encoding="utf-8-sig")


def setup_logger(outdir: Path) -> logging.Logger:
    logger = logging.getLogger("nist_isodb_extractor")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(outdir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cif-root", action="append", required=True, help="CIF root directory. Repeat for multiple roots.")
    ap.add_argument("--nist-root", required=True, help="Local NIST-ISODB isodb-library directory or Library subdirectory.")
    ap.add_argument("--out-dir", required=True, help="Output directory; existing source data are never overwritten.")
    ap.add_argument("--ongari-root", default="", help="Optional local danieleongari/matching_isodb_csd checkout.")
    ap.add_argument("--no-resume", action="store_true", help="Rebuild cached CIF inventory.")
    args = ap.parse_args()

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("NIST-ISODB extractor started")
    logger.info("Limitations: CSD server access is not attempted; matching uses local CIFs, public NIST JSON, and optional public Ongari tables.")
    cifs = load_cif_inventory([Path(p) for p in args.cif_root], outdir / "cif_inventory.csv", not args.no_resume, logger)
    ongari = load_ongari_index(Path(args.ongari_root) if args.ongari_root else None, logger)
    process_nist(Path(args.nist_root), cifs, outdir, ongari, logger)
    logger.info("Done. Outputs written to %s", outdir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
