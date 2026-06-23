#!/usr/bin/env python
import os
import pandas as pd
import numpy as np
from glob import glob
import sys

# Paths
# home_dir = os.path.dirname(os.path.abspath(__file__))
# PROCESSED_LOGS_DIR = os.path.join(home_dir, "logdata")
# OUTPUT_DIR = os.path.join(home_dir, "logdata", "target")
# DATASET_LIST_FILE = "dataset_10.txt"  # Looks for this file in root
# Paths
home_dir = os.path.dirname(os.path.abspath(__file__))
PROCESSED_LOGS_DIR = os.path.join(home_dir, "out", "251110", "event_logs_processed_UNIFORM")
OUTPUT_DIR = os.path.join(PROCESSED_LOGS_DIR, "target")

# Core Activities
CORE_ACTIVITIES = [
    "MOULDING", "ASSEMBLY_1", "ASSEMBLY_2", "SORTING", "PACKAGING"
]

def extract_activities_from_log(df):
    activities = df['activity'].unique()
    present_core = []
    inspection_stages = []
    for act in activities:
        if act in CORE_ACTIVITIES:
            present_core.append(act)
        elif str(act).startswith('INSPECTION'):
            inspection_stages.append(act)
    return sorted(present_core) + sorted(inspection_stages)

def extract_resources_from_log(df):
    resource_map = {}
    for activity in df['activity'].unique():
        resources = sorted(df[df['activity'] == activity]['resource'].unique())
        resource_map[activity] = resources
    return resource_map

def compute_cycle_time_per_resource(df, activity_name, resource_name):
    """
    Compute Flow Time (Wait + Process) for the resource.
    """
    def calc_cycle_time_for_case(case_df):
        case_df = case_df.sort_values('Complete Timestamp')
        
        # Get case start time
        case_start_time = case_df['Complete Timestamp'].min()
        if 'Start Timestamp' in case_df.columns:
            case_start_time = case_df['Start Timestamp'].min()

        # Shift timestamps
        case_df['prev_complete'] = case_df['Complete Timestamp'].shift(1).fillna(case_start_time)
        
        # Calculate Flow Time
        case_df['flow_time_segment'] = case_df['Complete Timestamp'] - case_df['prev_complete']
        
        # Filter for resource
        resource_events = case_df[(case_df['activity'] == activity_name) & 
                                  (case_df['resource'] == resource_name)]
        
        if resource_events.empty:
            case_df[f'cycletime_{resource_name}'] = -1
        else:
            total_cycle_time = resource_events['flow_time_segment'].sum()
            if total_cycle_time < 0: total_cycle_time = 0
            case_df[f'cycletime_{resource_name}'] = total_cycle_time
        
        return case_df
    
    return df.groupby('case_id', group_keys=False).apply(calc_cycle_time_for_case)

def compute_machine_gateway(df, activity_name, machines_list):
    def calc_gateway_for_case(case_df):
        case_df = case_df.sort_values('Complete Timestamp')
        activity_events = case_df[case_df['activity'] == activity_name]
        
        if activity_events.empty:
            case_df[f'gateway_MACHINE_{activity_name}'] = -1
        else:
            machine_used = activity_events['resource'].iloc[0]
            try:
                machine_idx = machines_list.index(machine_used)
            except ValueError:
                machine_idx = -1
            case_df[f'gateway_MACHINE_{activity_name}'] = machine_idx
        return case_df
    return df.groupby('case_id', group_keys=False).apply(calc_gateway_for_case)

def compute_qc_rework_gateway(df, activity_name):
    def calc_gateway_for_case(case_df):
        case_df = case_df.sort_values('Complete Timestamp')
        activity_events = case_df[case_df['activity'] == activity_name]
        if activity_events.empty:
            case_df[f'gateway_QC_AFTER_{activity_name}'] = -1
        elif len(activity_events) == 1:
            case_df[f'gateway_QC_AFTER_{activity_name}'] = 0
        else:
            case_df[f'gateway_QC_AFTER_{activity_name}'] = 1
        return case_df
    return df.groupby('case_id', group_keys=False).apply(calc_gateway_for_case)

def generate_target_file(log_path, OUTPUT_DIR):
    print(f"\nProcessing: {os.path.basename(log_path)}")
    try:
        df = pd.read_csv(log_path, sep=';')
    except Exception as e:
        print(f"  Error reading csv: {e}")
        return

    activities_to_predict = extract_activities_from_log(df)
    resource_map = extract_resources_from_log(df)
    
    print(f"  Activities: {activities_to_predict}")
    
    all_resource_cols = []
    gateway_cols = []
    
    for activity in activities_to_predict:
        machines = resource_map.get(activity, [])
        for machine in machines:
            df = compute_cycle_time_per_resource(df, activity, machine)
            all_resource_cols.append(f'cycletime_{machine}')
        if len(machines) > 1:
            df = compute_machine_gateway(df, activity, machines)
            gateway_cols.append(f'gateway_MACHINE_{activity}')
    
    # --- FIXED QC SELECTION LOGIC ---
    qc_activities = []
    for act in activities_to_predict:
        # Include Core Activities AND Inspections
        if act in CORE_ACTIVITIES or str(act).startswith("INSPECTION"):
            qc_activities.append(act)
    
    for activity in qc_activities:
        df = compute_qc_rework_gateway(df, activity)
        gateway_cols.append(f'gateway_QC_AFTER_{activity}')
    # -------------------------------
    
    target_cols = ['case_id'] + all_resource_cols + gateway_cols
    # Take first row per case (targets are case-level)
    target_df = df.groupby('case_id').first()[
        [col for col in target_cols[1:] if col in df.columns]
    ].reset_index()
    
    rename_map = {}
    for col in target_df.columns:
        if col.startswith('cycletime_'):
            rename_map[col] = col.replace('cycletime_', '')
        elif col.startswith('gateway_'):
            rename_map[col] = col.replace('gateway_', '')
    
    target_df = target_df.rename(columns=rename_map)
    
    base_name = os.path.basename(log_path)
    output_path = os.path.join(OUTPUT_DIR, f"target_{base_name}")
    target_df.to_csv(output_path, index=False)
    print(f"  ✓ Saved: {output_path}")

# def main():
#     if not os.path.exists(DATASET_LIST_FILE):
#         print(f"ERROR: {DATASET_LIST_FILE} not found.")
#         return

#     print(f"Reading logs from {DATASET_LIST_FILE}...")
#     with open(DATASET_LIST_FILE, 'r') as f:
#         filenames = [line.strip() for line in f if line.strip()]
    
#     log_files = []
#     for fn in filenames:
#         full_path = os.path.join(PROCESSED_LOGS_DIR, fn)
#         if os.path.exists(full_path):
#             log_files.append(full_path)
#         else:
#             print(f"  Warning: File not found: {fn}")
                
#     if not log_files:
#         print("No valid log files found.")
#         return

#     os.makedirs(OUTPUT_DIR, exist_ok=True)
    
#     for log_path in log_files:
#         generate_target_file(log_path, OUTPUT_DIR)

def main():
    log_files = sorted(glob(os.path.join(PROCESSED_LOGS_DIR, "*.csv")))

    if not log_files:
        print(f"No CSV files found in {PROCESSED_LOGS_DIR}")
        return

    print(f"Found {len(log_files)} logs in {PROCESSED_LOGS_DIR}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for log_path in log_files:
        generate_target_file(log_path, OUTPUT_DIR)
        
if __name__ == "__main__":
    main()