import os
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

# ============================================================
# CONFIG (edit these)
# ============================================================

# Allocation file that lists logs + bins
ALLOC_FILE = r"F:\Phan_KLU\simulrerun260619\out\251110\results\FIFO_EXP_alloc_3x3_QUANT_UNIFORM_H_norm_vs_D_paths.csv"

# Directories (relative to where you run this script)
VALID_DETAILED_DIR = os.path.join("results", "detailed")
PROCESSED_LOGS_DIR = r"F:\Phan_KLU\simulrerun260619\out\251110\event_logs_processed_UNIFORM"

# Output
OUT_XLSX = os.path.join("results", "FINAL_UNIFORM_TABLES_WITH_TRAD_BASELINES_70logs260619.xlsx")

# ------------------------------------------------------------------
# File name templates for each method (EDIT to match your filenames)
# Use {log_base} (log_name without .csv)
# ------------------------------------------------------------------
METHOD_TEMPLATES = {
    # Your existing ones:
    "DIRECT": "validation_direct_{log_base}_zero_combined_xgb_30.csv",
    "FA2":    "validation_FA2_{log_base}_zero_combined_xgb_30.csv",

    # TODO: replace with your actual SES/QT detailed validation filenames
    # Examples (placeholders):
    "SES":  "validation_SES_{log_base}_SES_Alpha01_continuous.csv",
    "QT":   "validation_QT_{log_base}_QT_LittlesLaw.csv",
}

# Traditional baselines (for BestTrad)
TRAD_METHODS = ["SES", "QT"]

# ============================================================
# HELPERS
# ============================================================

def _clean_case_id(series: pd.Series) -> pd.Series:
    """Keep only the numeric/original prefix before any '_' suffix, as in your existing script."""
    return series.astype(str).str.split('_').str[0]

def load_processed_log(log_path: str) -> pd.DataFrame:
    """Reads processed log CSV and returns df with total case duration map."""
    df = pd.read_csv(log_path, sep=";")
    # total duration per case = elapsed so far + remaining (at first event per case in processed log)
    df["total_dur"] = df["timesincecasestart"] + df["remtime"]
    return df

def build_case_total_duration_map(processed_log_df: pd.DataFrame) -> dict:
    """Map case_id -> total duration (cycle time)."""
    duration_map = processed_log_df.groupby("case_id")["total_dur"].first().to_dict()
    return {str(k): v for k, v in duration_map.items()}

def load_detailed(path: str) -> pd.DataFrame:
    """Load detailed validation CSV (expects ; separator) and standardize columns."""
    df = pd.read_csv(path, sep=";")
    need_cols = {"case_id", "nr_events", "actual", "predicted"}
    missing = need_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    df = df[list(need_cols)].copy()
    df["case_id"] = _clean_case_id(df["case_id"])
    df = df.dropna(subset=["case_id", "nr_events", "actual", "predicted"])
    df["nr_events"] = df["nr_events"].astype(int)
    return df

def summarize_wapes(detailed_df: pd.DataFrame, case_total_duration_map: dict) -> dict:
    """
    WAPE metrics (RemTime and CycleTime).
    - WAPE_RemTime: sum |err| / sum actual_remtime
    - WAPE_CycleTime: sum |err| / sum total_case_duration (stable scale)
    Also returns First3/Last3 based on prefix lengths available in detailed_df.
    """
    d = detailed_df.copy()
    d["case_total_duration"] = d["case_id"].map(case_total_duration_map)
    d = d.dropna(subset=["nr_events", "actual", "predicted", "case_total_duration"])
    if d.empty:
        return {}

    rows = []
    for k, g in d.groupby("nr_events"):
        abs_err = np.abs(g["actual"] - g["predicted"])
        rows.append({
            "nr_events": int(k),
            "abs_err_sum": float(abs_err.sum()),
            "actual_remtime_sum": float(g["actual"].sum()),
            "total_duration_sum": float(g["case_total_duration"].sum())
        })

    per_k = pd.DataFrame(rows).sort_values("nr_events")

    def wape(df_sub: pd.DataFrame, denom_col: str) -> float:
        denom = df_sub[denom_col].sum()
        if df_sub.empty or denom == 0:
            return 0.0
        return float(df_sub["abs_err_sum"].sum() / denom)

    return {
        "WAPE_RemTime_All": wape(per_k, "actual_remtime_sum"),
        "WAPE_CycleTime_All": wape(per_k, "total_duration_sum"),
        "WAPE_CycleTime_First3": wape(per_k.head(3), "total_duration_sum"),
        "WAPE_CycleTime_Last3": wape(per_k.tail(3), "total_duration_sum"),
    }

def mae_by_subset(df: pd.DataFrame, pred_col: str, actual_col: str = "actual") -> dict:
    """
    Compute MAE for All / First3 / Last3 prefix lengths based on what's present in df.
    Assumes df has columns: nr_events, actual, pred_col.
    """
    if df.empty:
        return {"MAE_All": 0.0, "MAE_First3": 0.0, "MAE_Last3": 0.0}

    lengths = sorted(df["nr_events"].unique())
    first3 = lengths[:3]
    last3 = lengths[-3:]

    def _mae(sub: pd.DataFrame) -> float:
        if sub.empty:
            return 0.0
        return float(mean_absolute_error(sub[actual_col], sub[pred_col]))

    return {
        "MAE_All": _mae(df),
        "MAE_First3": _mae(df[df["nr_events"].isin(first3)]),
        "MAE_Last3": _mae(df[df["nr_events"].isin(last3)]),
    }

def rag(mae_base: float, mae_fa2: float) -> float:
    if mae_base == 0:
        return 0.0
    return float((mae_base - mae_fa2) / mae_base)

def inner_join_predictions(dfs: dict, methods: list) -> pd.DataFrame:
    """
    Build an inner-joined wide table on (case_id, nr_events).
    Keeps a single 'actual' column (taken from the first method).
    Produces predicted_<METHOD> columns.
    """
    first = methods[0]
    base = dfs[first][["case_id", "nr_events", "actual", "predicted"]].copy()
    base = base.rename(columns={"predicted": f"predicted_{first}"})

    for m in methods[1:]:
        tmp = dfs[m][["case_id", "nr_events", "actual", "predicted"]].copy()
        tmp = tmp.rename(columns={"predicted": f"predicted_{m}", "actual": f"actual_{m}"})
        base = pd.merge(base, tmp, on=["case_id", "nr_events"], how="inner")

        # Optional sanity check: actuals should match
        if not base.empty:
            mismatch = (base["actual"] != base[f"actual_{m}"]).sum()
            if mismatch > 0:
                # Keep 'actual' from the first method; drop the other actual column
                pass
        base = base.drop(columns=[f"actual_{m}"], errors="ignore")

    return base

# ============================================================
# MAIN
# ============================================================

def main():
    if not os.path.exists(ALLOC_FILE):
        raise FileNotFoundError(f"Allocation file not found: {ALLOC_FILE}")

    alloc = pd.read_csv(ALLOC_FILE)[["log_name", "E_bin", "D_bin"]].drop_duplicates()
    results = []

    print(f"Total logs to process: {len(alloc)}")

    for _, row in alloc.iterrows():
        log_name = row["log_name"]
        log_base = log_name.replace(".csv", "")

        # Load processed log (needed for WAPE_CycleTime denominators)
        f_log = os.path.join(PROCESSED_LOGS_DIR, f"{log_base}.csv")
        if not os.path.exists(f_log):
            print(f"  ✗ Missing processed log for {log_name}: {f_log}")
            continue

        processed_log_df = load_processed_log(f_log)
        case_total_duration_map = build_case_total_duration_map(processed_log_df)

        # Load all available method detailed dfs for this log
        dfs = {}
        for method, tmpl in METHOD_TEMPLATES.items():
            f = os.path.join(VALID_DETAILED_DIR, tmpl.format(log_base=log_base))
            if os.path.exists(f):
                try:
                    dfs[method] = load_detailed(f)
                except Exception as e:
                    print(f"  ✗ Failed loading {method} for {log_name}: {e}")
            else:
                # missing is ok; comparisons will adapt
                pass

        if not dfs:
            print(f"  ✗ No detailed files found for {log_name}")
            continue

        rec = {
            "log_name": log_name,
            "H_norm_bin": row["E_bin"],
            "D_path_bin": row["D_bin"],
        }

        # ------------------------------------------------------------
        # Absolute metrics per method (computed on that method's rows)
        # ------------------------------------------------------------
        for method, df in dfs.items():
            # WAPEs
            w = summarize_wapes(df, case_total_duration_map)
            for k, v in w.items():
                rec[f"{method}_{k}"] = v

            # MAE(remtime) by subset
            m = mae_by_subset(df, pred_col="predicted")
            for k, v in m.items():
                rec[f"{method}_{k}"] = v

        # ------------------------------------------------------------
        # Relative metrics: FA2 vs BestTrad (MAIN)
        # Uses common intersection across FA2 + ALL traditional baselines.
        # ------------------------------------------------------------
        if "FA2" in dfs and all(m in dfs for m in TRAD_METHODS):
            methods_for_besttrad = ["FA2"] + TRAD_METHODS
            merged_trad = inner_join_predictions(dfs, methods_for_besttrad)

            if not merged_trad.empty:
                # Compute MAE for each method on the SAME rows
                mae_fa2 = mae_by_subset(merged_trad, pred_col="predicted_FA2")

                trad_maes = {}
                for m in TRAD_METHODS:
                    trad_maes[m] = mae_by_subset(merged_trad, pred_col=f"predicted_{m}")

                # Best traditional per subset
                for subset_key in ["MAE_All", "MAE_First3", "MAE_Last3"]:
                    best_m = min(TRAD_METHODS, key=lambda mm: trad_maes[mm][subset_key])
                    best_mae = trad_maes[best_m][subset_key]
                    fa2_mae = mae_fa2[subset_key]

                    rec[f"BestTrad_{subset_key}"] = best_mae
                    rec[f"BestTrad_Method_{subset_key}"] = best_m
                    rec[f"RAG_FA2_vs_BestTrad_{subset_key.replace('MAE_', '')}"] = rag(best_mae, fa2_mae)
            else:
                rec["RAG_FA2_vs_BestTrad_All"] = 0.0
                rec["RAG_FA2_vs_BestTrad_First3"] = 0.0
                rec["RAG_FA2_vs_BestTrad_Last3"] = 0.0

        # ------------------------------------------------------------
        # Relative metrics: FA2 vs Direct (SECONDARY / TAX)
        # Uses intersection across FA2 + DIRECT.
        # ------------------------------------------------------------
        if "FA2" in dfs and "DIRECT" in dfs:
            merged_dir = inner_join_predictions(dfs, ["FA2", "DIRECT"])

            if not merged_dir.empty:
                mae_fa2_dir = mae_by_subset(merged_dir, pred_col="predicted_FA2")
                mae_dir = mae_by_subset(merged_dir, pred_col="predicted_DIRECT")

                # DEBUG (optional)
                print(log_base, "merged_dir rows:", len(merged_dir))
                print("MAE_DIRECT:", mae_dir, "MAE_FA2:", mae_fa2_dir)

                rec["RAG_FA2_vs_Direct_All"] = rag(mae_dir["MAE_All"], mae_fa2_dir["MAE_All"])
                rec["RAG_FA2_vs_Direct_First3"] = rag(mae_dir["MAE_First3"], mae_fa2_dir["MAE_First3"])
                rec["RAG_FA2_vs_Direct_Last3"] = rag(mae_dir["MAE_Last3"], mae_fa2_dir["MAE_Last3"])
            else:
                rec["RAG_FA2_vs_Direct_All"] = 0.0
                rec["RAG_FA2_vs_Direct_First3"] = 0.0
                rec["RAG_FA2_vs_Direct_Last3"] = 0.0


        results.append(rec)
        print(f"  ✓ Processed {log_name} ({len(dfs)} methods found)")

    if not results:
        print("No results collected.")
        return

    final_df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(OUT_XLSX), exist_ok=True)
    final_df.to_excel(OUT_XLSX, index=False)
    print(f"\nSUCCESS: Results saved to {OUT_XLSX}")

if __name__ == "__main__":
    main()

# import pandas as pd
# import re
# import os

# # Your paths
# VALID_DETAILED_DIR = os.path.join("results", "detailed")
# PROCESSED_LOGS_DIR = "logdata"
# log_base = "FIFO_EXP_l0.28_dedicated_C1_V18_A5_QC97_identical"

# # New cleaning function
# def _clean_case_id(series):
#     def extract_core_id(val):
#         s = str(val).strip()
#         if s.isdigit():
#             return s
#         parts = s.split('_')
#         if len(parts) == 1:
#             match = re.search(r'(\d+)', s)
#             return match.group(1) if match else s
#         for part in parts:
#             if part.lower() in ['case', 'id', 'prefix']:
#                 continue
#             try:
#                 num = int(part)
#                 if num > 30:
#                     return str(num)
#             except ValueError:
#                 continue
#         for part in parts:
#             if part.isdigit():
#                 return part
#         return parts[0]
#     return series.apply(extract_core_id)

# # Load files
# fa2 = pd.read_csv(os.path.join(VALID_DETAILED_DIR, f"validation_FA2_{log_base}_zero_combined_xgb_30.csv"), sep=";")
# direct = pd.read_csv(os.path.join(VALID_DETAILED_DIR, f"validation_direct_{log_base}_zero_combined_xgb_30.csv"), sep=";")
# proc = pd.read_csv(os.path.join(PROCESSED_LOGS_DIR, f"{log_base}.csv"), sep=";")

# print("=== BEFORE CLEANING ===")
# print(f"FA2 sample:      {fa2['case_id'].head(5).tolist()}")
# print(f"DIRECT sample:   {direct['case_id'].head(5).tolist()}")
# print(f"Processed sample: {proc['case_id'].head(5).tolist()}")

# print("\n=== AFTER CLEANING ===")
# print(f"FA2 cleaned:      {_clean_case_id(fa2['case_id']).head(5).tolist()}")
# print(f"DIRECT cleaned:   {_clean_case_id(direct['case_id']).head(5).tolist()}")
# print(f"Processed cleaned: {_clean_case_id(proc['case_id']).head(5).tolist()}")

# # Check overlaps
# fa2_clean = set(_clean_case_id(fa2['case_id']))
# dir_clean = set(_clean_case_id(direct['case_id']))
# proc_clean = set(_clean_case_id(proc['case_id']))

# print(f"\n=== OVERLAPS ===")
# print(f"FA2 ∩ DIRECT: {len(fa2_clean & dir_clean)}")
# print(f"FA2 ∩ Processed: {len(fa2_clean & proc_clean)}")
# print(f"DIRECT ∩ Processed: {len(dir_clean & proc_clean)}")
