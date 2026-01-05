# -*- coding: utf-8 -*-
# Prepare a 1,000-sample, balanced PTB-XL subset for ecg-image-kit image generation (Windows-friendly)

import os, shutil, ast, sys
import pandas as pd
from pathlib import Path
from collections import defaultdict
from random import seed

# ---------- EDIT THESE 3 PATHS ----------
PTBXL_ROOT = r"C:\Users\SARIR\Desktop\ECG\ECG_PROJECT\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
OUTPUT_ROOT = r"C:\Users\SARIR\Desktop\Disease Recognition_ECG\My_ECG_2"  # where to put results
ECG_IMAGE_KIT_INPUT_DIR = os.path.join(OUTPUT_ROOT, "PTBXL_1000_input")  # new input dir for ecg-image-kit
# ---------------------------------------

seed(42)

CSV_DB = os.path.join(PTBXL_ROOT, "ptbxl_database.csv")
CSV_SCP = os.path.join(PTBXL_ROOT, "scp_statements.csv")

# Load metadata
db = pd.read_csv(CSV_DB)
scp = pd.read_csv(CSV_SCP)

# --- Resolve column names across PTB-XL versions ---
# Code column can be 'scp_code' or 'Unnamed: 0' (sometimes 'scp')
code_col = next((c for c in ["scp_code", "Unnamed: 0", "scp"] if c in scp.columns), None)
if code_col is None:
    raise KeyError(f"Cannot find SCP code column in scp_statements.csv. Columns: {list(scp.columns)}")

# Superclass column can be 'diagnostic_superclass' (older docs) or 'diagnostic_class' (v1.0.3)
super_col = "diagnostic_superclass" if "diagnostic_superclass" in scp.columns else (
            "diagnostic_class" if "diagnostic_class" in scp.columns else None)
if super_col is None:
    raise KeyError(f"Cannot find diagnostic superclass/class column. Columns: {list(scp.columns)}")

# Keep only diagnostic statements and map SCP -> superclass
scp = scp.rename(columns={code_col: "scp_code"})
diag_map = scp[(scp["diagnostic"] == 1) & (scp[super_col].notna())].set_index("scp_code")[super_col]

DIAG_SUPERS = ["NORM", "MI", "STTC", "HYP", "CD"]

def get_supers(scp_codes_str):
    """Return sorted list of diagnostic superclasses present in a record."""
    try:
        codes = ast.literal_eval(scp_codes_str)  # dict {code: likelihood}
    except Exception:
        return []
    supers = set()
    for code in codes.keys():
        if code in diag_map.index:
            val = diag_map.loc[code]
            if pd.notna(val):
                supers.add(val)
    return sorted([c for c in supers if c in DIAG_SUPERS])

db["supers"] = db["scp_codes"].apply(get_supers)

# Use folds 1..8 and keep single-label at superclass level
train = db[db["strat_fold"].isin(range(1, 9))].copy()
single = train[train["supers"].apply(lambda xs: len(xs) == 1)].copy()
single["super"] = single["supers"].apply(lambda xs: xs[0])

# One record per (patient, superclass)
single = single.sort_values(["patient_id", "ecg_id"])
single = single.groupby(["patient_id", "super"], as_index=False).first()

# Balanced sample: 200 per class
desired_per_class = 200
samples = []
for cls in DIAG_SUPERS:
    pool = single[single["super"] == cls]
    take = min(desired_per_class, len(pool))
    if take < desired_per_class:
        print(f"[WARN] {cls}: only {len(pool)} available with strict single-label. Taking {take}.", file=sys.stderr)
    samples.append(pool.sample(take, random_state=42))
samples = pd.concat(samples, ignore_index=True)

# Prepare ecg-image-kit input directory
in_dir = Path(ECG_IMAGE_KIT_INPUT_DIR)
if in_dir.exists():
    shutil.rmtree(in_dir)
(in_dir / "records500").mkdir(parents=True, exist_ok=True)
(in_dir / "records100").mkdir(parents=True, exist_ok=True)

def copy_record(relative_without_ext, target_root):
    src_dat = Path(PTBXL_ROOT) / (relative_without_ext + ".dat")
    src_hea = Path(PTBXL_ROOT) / (relative_without_ext + ".hea")
    if not src_dat.exists() or not src_hea.exists():
        return False
    dst_dat = Path(target_root) / (relative_without_ext + ".dat")
    dst_hea = Path(target_root) / (relative_without_ext + ".hea")
    dst_dat.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dat, dst_dat)
    shutil.copy2(src_hea, dst_hea)
    return True

rows, missing = [], []
for _, r in samples.iterrows():
    hr_rel = r["filename_hr"].replace("\\", "/")
    lr_rel = r["filename_lr"].replace("\\", "/")
    ok = copy_record(hr_rel, in_dir) or copy_record(lr_rel, in_dir)
    if not ok:
        missing.append(hr_rel)
        continue
    chosen_rel = hr_rel if (Path(PTBXL_ROOT) / (hr_rel + ".dat")).exists() else lr_rel
    rows.append({
        "ecg_id": int(r["ecg_id"]),
        "patient_id": int(r["patient_id"]),
        "superclass": r["super"],
        "relative_wfdb": chosen_rel
    })

manifest = pd.DataFrame(rows)
manifest.to_csv(in_dir / "labels.csv", index=False)

print(f"[DONE] Copied {len(manifest)} WFDB records to: {in_dir}")
if missing:
    print(f"[WARN] Missing {len(missing)} records that could not be copied. First few:\n  " +
          "\n  ".join(missing[:5]))
