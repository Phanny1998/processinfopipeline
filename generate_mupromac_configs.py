#!/usr/bin/env python
"""
Auto-generate JSON dataset configuration files for MuProMAC logs
to be used with the flow-analysis-predictions pipeline (Pipeline 2).

This script:
1. Finds all processed MuProMAC event logs
2. Extracts all machines (resources) from each log
3. Creates complete JSON config files with resource-level labels for FA method
4. Saves configs to core/dataset_params/

MODIFIED VERSION: Now includes label_num_cols and label_cat_cols for resource-level FA!
"""

import os
import json
import glob
import pandas as pd

# Path configuration
#PROCESSED_LOGS_DIR = "C:/Users/990215322/Desktop/MuProMAC/out/251110/event_logs_processed_v2" -> uneven log version
PROCESSED_LOGS_DIR = "out/251110/event_logs_processed_UNIFORM"
DATASET_PARAMS_DIR = "core/dataset_params"

# Core activities (for QC gateways)
CORE_ACTIVITIES = [
    "MOULDING",
    "ASSEMBLY_1", 
    "ASSEMBLY_2",
    "SORTING",
    "PACKAGING"
]


def extract_resources_from_log(log_path):
    """
    Extract unique resources (machines) grouped by station.
    Returns dict: {activity: [sorted list of machines]}
    """
    try:
        df = pd.read_csv(log_path, sep=';')
        
        resource_map = {}
        for activity in df['activity'].unique():
            resources = sorted(df[df['activity'] == activity]['resource'].unique())
            resource_map[activity] = resources
        
        return resource_map
    except Exception as e:
        print(f"  ERROR reading {os.path.basename(log_path)}: {e}")
        return {}


def extract_activities_from_log(log_path):
    """
    Extract unique activities from log.
    Returns list of activities (core + inspection stages).
    """
    try:
        df = pd.read_csv(log_path, sep=';')
        activities = df['activity'].unique()
        
        present_core = []
        inspection_stages = []
        
        for act in activities:
            if act in CORE_ACTIVITIES:
                present_core.append(act)
            elif act.startswith('INSPECTION_'):
                inspection_stages.append(act)
        
        return sorted(present_core) + sorted(inspection_stages)
    except Exception as e:
        print(f"  ERROR reading {os.path.basename(log_path)}: {e}")
        return []


def generate_label_columns(resource_map, activities):
    """
    Generate label_num_cols and label_cat_cols from resource map.
    
    Returns:
    - label_num_cols: list of machine cycle time columns (MOULDING_MACHINE_1, etc.)
    - label_cat_cols: list of gateway columns (MACHINE_MOULDING, QC_AFTER_MOULDING, etc.)
    """
    label_num_cols = []
    label_cat_cols = []
    
    # Add machine cycle time columns (numeric)
    for activity in activities:
        machines = resource_map.get(activity, [])
        for machine in machines:
            label_num_cols.append(machine)
        
        # Add machine selection gateway (categorical) if >1 machine
        if len(machines) > 1:
            label_cat_cols.append(f"MACHINE_{activity}")
    
    # Add QC rework gateways (categorical)
    qc_activities = [act for act in activities if act in CORE_ACTIVITIES]
    for activity in qc_activities:
        label_cat_cols.append(f"QC_AFTER_{activity}")
    
    return label_num_cols, label_cat_cols


def create_config(log_path):
    df = pd.read_csv(log_path, sep=';')

    case_lengths = df.groupby('case_id').size()        # or df.groupby('case_id')['event_nr'].max()
    Lmax = int(case_lengths.max())
    K = min(20, Lmax - 1)                              # -1 matches repo rule: only prefixes where full_length > k
    K = max(2, K)

    # Extract resources and activities
    resource_map = extract_resources_from_log(log_path)
    activities = extract_activities_from_log(log_path)
    
    if not resource_map or not activities:
        return None
    
    # Generate label columns
    label_num_cols, label_cat_cols = generate_label_columns(resource_map, activities)
    
    # Create config
    config = {
        "case_id_col": "case_id",
        "activity_col": "activity",
        "timestamp_col": "Complete Timestamp",
        
        # Dynamic categorical features (change over the case)
        "dynamic_cat_cols": [
            "activity",
            "resource"
        ],
        
        # Static categorical features (per-case, fixed from start)
        "static_cat_cols": [
            "scenario",
            "method", 
            "process"
        ],
        
        # Dynamic numeric features (change over time)
        "dynamic_num_cols": [
            "activity_duration",
            "timesincelastevent",
            "timesincecasestart",
            "event_nr",
            "open_cases"
        ],
        
        # Static numeric features (per-case, fixed from start)
        "static_num_cols": [
            "l",
            "simulation_run"
        ],
        
        # FA method: Machine cycle times to predict (numeric)
        "regression_activities": label_num_cols,
        
        # FA method: Gateways to predict (categorical)
        "gateways": label_cat_cols,
        
        # Maximum prefix length to consider
        "max_prefix_length": K
    }
    
    return config


def main():
    """Generate complete JSON configs for all MuProMAC logs."""
    
    # Find all processed logs
    log_pattern = os.path.join(PROCESSED_LOGS_DIR, "*.csv")
    log_files = glob.glob(log_pattern)
    
    if not log_files:
        print(f"ERROR: No CSV files found in {PROCESSED_LOGS_DIR}")
        print("Current directory:", os.getcwd())
        print("\nTrying alternative path...")
        log_pattern_alt = "../out/251110/event_logs_processed_v2/*.csv"
        log_files = glob.glob(log_pattern_alt)
        
        if not log_files:
            print("ERROR: No CSV files found in alternative path either")
            return
    
    log_files = sorted(log_files)
    print(f"Found {len(log_files)} MuProMAC log files\n")
    
    # Create dataset_params directory if it doesn't exist
    os.makedirs(DATASET_PARAMS_DIR, exist_ok=True)
    
    created_count = 0
    
    for log_path in log_files:
        base_name = os.path.basename(log_path).replace(".csv", "")
        print(f"Processing: {base_name}")
        
        # Create config
        config = create_config(log_path)
        
        if config is None:
            print(f"  ✗ FAILED to create config")
            continue
        
        # Print summary
        num_machines = len(config['regression_activities'])
        num_gateways = len(config['gateways'])
        print(f"  Machines: {num_machines}, Gateways: {num_gateways}")
        
        # Save JSON config
        json_filename = f"{base_name}.json"
        json_path = os.path.join(DATASET_PARAMS_DIR, json_filename)
        
        with open(json_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"  ✓ Created: {json_filename}\n")
        created_count += 1
    
    print(f"{'='*70}")
    print(f"SUCCESS: Created {created_count}/{len(log_files)} JSON configuration files")
    print(f"Location: {DATASET_PARAMS_DIR}/")
    print(f"\nConfig structure:")
    print(f"  - regression_activities: Machine cycle time predictions (numeric)")
    print(f"    Example: MOULDING_MACHINE_1, LINE_ASSEMBLY1_2, etc.")
    print(f"  - gateways: Gateway predictions (categorical)")
    print(f"    Example: MACHINE_MOULDING (which machine), QC_AFTER_MOULDING (rework)")
    print(f"\nNext steps:")
    print(f"  1. Run: python generate_fa_targets_resource_level.py")
    print(f"  2. Run: python generate_fa_formulas_resource_level.py")
    print(f"  3. Test: cd core && python optimize_hyperparameters_FA2.py <dataset> zero combined xgb 30 50")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()