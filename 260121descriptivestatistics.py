import os
import pandas as pd
import numpy as np
import glob

# ============================================================
# CONFIGURATION
# ============================================================
# 1. The Source of Truth (The Standardized Logs)
LOG_DIR = r"out/251110/stable_logs_uniform_trimmed"

# 2. The Allocation File (for Structure & Bins)
ALLOC_FILE = r"out/251110/results/FIFO_EXP_alloc_3x3_QUANT_UNIFORM_H_norm_vs_D_paths.csv"

# 3. Outputs (Now .xlsx)
OUT_TABLE_1 = r"out/251110/results/THESIS_TABLE_1_POPULATION.xlsx"
OUT_TABLE_2 = r"out/251110/results/THESIS_TABLE_2_GROUPS.xlsx"

# ============================================================
# LOGIC
# ============================================================

def get_log_physics(filepath):
    """Calculates granular statistics from the raw event log."""
    try:
        df = pd.read_csv(filepath)
        
        # 1. Volume Metrics
        n_events = len(df)
        n_cases = df['case_id'].nunique()
        
        # 2. Time Metrics (Cycle Time per Case)
        # Group by Case ID to get Min and Max timestamp
        case_times = df.groupby('case_id')['timestamp'].agg(['min', 'max'])
        case_times['duration'] = case_times['max'] - case_times['min']
        
        mean_time = case_times['duration'].mean()
        
        # 3. Variants (Unique Paths)
        # Sort by time to ensure correct sequence
        df_sorted = df.sort_values(['case_id', 'timestamp'])
        
        # Clean activity names (remove _1, _2 machine IDs for variant counting)
        df_sorted['act_clean'] = df_sorted['activity'].astype(str).apply(lambda x: x.split('_')[0])
        
        variants = df_sorted.groupby('case_id')['act_clean'].apply(lambda x: ','.join(x))
        n_variants = variants.nunique()
        
        return {
            "log_name": os.path.basename(filepath),
            "N_Events": n_events,
            "N_Cases": n_cases,
            "Mean_CycleTime": mean_time,
            "N_Variants": n_variants
        }
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None

def main():
    # --- STEP 1: Load Allocations ---
    if not os.path.exists(ALLOC_FILE):
        print(f"ERROR: Allocation file not found at {ALLOC_FILE}")
        return
    
    df_alloc = pd.read_csv(ALLOC_FILE)
    print(f"Loaded allocation info for {len(df_alloc)} logs.")

    # --- STEP 2: Compute Physics from Raw Logs ---
    print("Computing physics for all logs (this may take a moment)...")
    physics_data = []
    
    for log_name in df_alloc['log_name']:
        full_path = os.path.join(LOG_DIR, log_name)
        if os.path.exists(full_path):
            stats = get_log_physics(full_path)
            if stats:
                physics_data.append(stats)
        else:
            print(f"  Warning: Log file not found in directory: {log_name}")

    df_physics = pd.DataFrame(physics_data)
    
    # --- STEP 3: Merge ---
    full_df = pd.merge(df_alloc, df_physics, on='log_name', how='inner')
    
    print(f"Successfully merged data for {len(full_df)} logs.")

    # --- STEP 4: Generate Table 1 (Population Summary) ---
    cols_table1 = {
        'N_Cases': 'Cases (N)',
        'N_Events': 'Total Events',
        'Mean_CycleTime': 'Process Cycle Time', 
        'N_Variants': 'Unique Variants',
        'H_norm': 'Path Entropy (H)',
        'D_paths': 'Struct. Complexity (D)'
    }
    
    t1_subset = full_df[list(cols_table1.keys())].rename(columns=cols_table1)
    
    # Calculate stats
    t1 = t1_subset.describe().T
    t1 = t1[['mean', 'std', 'min', '50%', 'max']]
    t1.columns = ['Mean', 'Std Dev', 'Min', 'Median', 'Max']
    t1 = t1.round(2)
    
    # Export to Excel (index=True keeps the row names like "Cases (N)")
    t1.to_excel(OUT_TABLE_1, index=True)
    print("\n" + "="*60)
    print("TABLE 1: DESCRIPTIVE STATISTICS (N=111 Logs)")
    print("="*60)
    print(t1)

    # --- STEP 5: Generate Table 2 (Group Summary) ---
    cols_table2 = ['H_norm', 'D_paths', 'Mean_CycleTime', 'N_Variants']
    
    t2 = full_df.groupby(['E_bin', 'D_bin'])[cols_table2].mean()
    t2['Count'] = full_df.groupby(['E_bin', 'D_bin']).size()
    
    t2 = t2[['Count', 'H_norm', 'D_paths', 'Mean_CycleTime', 'N_Variants']]
    
    t2_rename = {
        'H_norm': 'Avg H_norm',
        'D_paths': 'Avg D_path',
        'Mean_CycleTime': 'Avg Cycle Time',
        'N_Variants': 'Avg Variants'
    }
    t2 = t2.rename(columns=t2_rename).round(2)
    
    # Export to Excel (index=True keeps the Group Labels L-L, L-M, etc.)
    t2.to_excel(OUT_TABLE_2, index=True)
    print("\n" + "="*60)
    print("TABLE 2: EXPERIMENTAL DESIGN GROUPS (3x3 Matrix)")
    print("="*60)
    print(t2)
    
    print(f"\nSuccess! Files saved:\n1. {OUT_TABLE_1}\n2. {OUT_TABLE_2}")

# --- STEP 3b: Export per-log table for online appendix ---
    OUT_APPENDIX = r"out/251110/results/THESIS_APPENDIX_PER_LOG.xlsx"

    appendix_cols = {
        'log_name': 'Dataset',
        'H_norm': 'H_norm',
        'D_paths': 'D_path',
        'E_bin': 'H_norm Class',
        'D_bin': 'D_path Class',
        'N_Cases': 'Cases (N)',
        'N_Events': 'Total Events',
        'Mean_CycleTime': 'Mean Cycle Time',
        'N_Variants': 'Unique Paths (K)'
    }

    df_appendix = full_df[list(appendix_cols.keys())].rename(columns=appendix_cols)
    df_appendix = df_appendix.sort_values(['D_path Class', 'H_norm Class']).round(3)
    df_appendix.to_excel(OUT_APPENDIX, index=False)
    print(f"Appendix table saved to {OUT_APPENDIX}")

if __name__ == "__main__":
    main()
