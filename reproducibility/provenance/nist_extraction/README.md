# NIST-ISODB experimental isotherm extractor

This tool scans local CIF files, parses a local checkout of `NIST-ISODB/isodb-library`, filters single-component experimental isotherms for 11 target adsorbates, and writes matched point-level CSV files for model validation.

## Install

```powershell
cd E:\raspadata\totalset_all\nist_isodb_extractor
python -m pip install -r requirements.txt
```

Recommended data checkout:

```powershell
git clone https://github.com/NIST-ISODB/isodb-library.git E:\data\isodb-library
git clone https://github.com/danieleongari/matching_isodb_csd.git E:\data\matching_isodb_csd
```

If GitHub or CSD access is unavailable, download/unzip those public repositories manually and point the script at the local folders. The script does not query the commercial CSD service.

## Run

```powershell
python .\run_nist_isodb_extraction.py `
  --cif-root "E:\raspadata\totalset_all\CoREMOF 2019-10 1021 acs jced 9b00835-all-mofdb-version_dc8a0295db" `
  --cif-root "E:\raspadata\totalset_all\hMOF-10 1021 acs jpcc 6b08729-all-mofdb-version_dc8a0295db" `
  --nist-root "E:\data\isodb-library" `
  --ongari-root "E:\data\matching_isodb_csd" `
  --out-dir "E:\raspadata\totalset_all\nist_isodb_results"
```

Use `--no-resume` to rebuild `cif_inventory.csv`; otherwise that inventory is reused for breakpoint-style reruns.

## Outputs

- `cif_inventory.csv`: parsed CIF filename, path, database identifiers, DOI, formula, cell parameters, space group, composition, SHA1, parse status.
- `matched_isotherm_summary.csv`: one row per matched NIST isotherm, including gas, NIST material hashkey/name, DOI fields, match grade, evidence, CIF path, units and point count.
- `matched_isotherm_points.csv`: one row per data point, preserving raw pressure/loading and adding converted `pressure_bar`, `adsorption_mol_kg`, temperature in K when available, plus conversion status.
- `manual_review.csv`: weak matches, unmatched materials, unknown units, relative pressure without `p0`, unknown absolute/excess basis, parse issues.
- `unmatched_nist_materials.csv`: target-gas experimental isotherms whose materials were not linked to a local CIF.
- `gas_statistics.csv`: matched material, isotherm and point counts by gas.
- `run.log`: progress, limitations and warnings.

## Matching Grades

- `A`: unique CSD/COD-style structure identifier match, or public Ongari NIST-ISODB/CSD mapping leads to a matching local CIF. Pore-volume validation is recorded as unavailable unless the relevant fields exist in your input tables.
- `B`: reliable DOI/identifier-style evidence but no pore-volume validation.
- `C`: name/formula-style similarity only; keep for manual review.
- `unmatched`: no local CIF candidate was found.

## Checks

1. Inspect `gas_statistics.csv` for coverage by gas.
2. Sort `manual_review.csv` by `review_reason`, `match_grade`, and `gas`.
3. For model validation, start with A/B rows from `matched_isotherm_points.csv`.
4. Do not discard C/unmatched rows blindly; they are retained to support manual curation.
