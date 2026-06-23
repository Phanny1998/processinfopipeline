#!/usr/bin/env python
import os
import pandas as pd
import numpy as np
import json
import sys
from glob import glob

# Paths
home_dir = os.path.dirname(os.path.abspath(__file__))
DATASET_PARAMS_DIR = os.path.join(home_dir, "core", "dataset_params")
TARGET_DIR = os.path.join(home_dir, "out", "251110", "event_logs_processed_UNIFORM", "target")
OUTPUT_BASE_DIR = os.path.join(home_dir, "formulas")
PROCESSED_LOGS_DIR = os.path.join(home_dir, "out", "251110", "event_logs_processed_UNIFORM")
#DATASET_LIST_FILE = "dataset_10.txt"

CORE_SEQUENCE = ["MOULDING", "ASSEMBLY_1", "ASSEMBLY_2", "SORTING", "PACKAGING"]

def extract_activities_from_log(df):
    activities = df['activity'].unique()
    present_core = [core for core in CORE_SEQUENCE if core in activities]
    inspection_stages = sorted([act for act in activities if act.startswith("INSPECTION_")])
    return present_core + inspection_stages

def extract_resources_from_log(df):
    resource_map = {}
    for activity in df['activity'].unique():
        resources = sorted(df[df['activity'] == activity]['resource'].unique())
        resource_map[activity] = resources
    return resource_map

def generate_dynamic_formula(activities, resource_map, p_start, completed_resources):
    """
    Generates a formula that ONLY includes resources that have NOT yet completed.
    This implements the "True" Flow Analysis logic.
    """
    station_terms = []
    
    for activity in activities:
        machines = resource_map.get(activity, [])
        if not machines: continue

        # Check if ANY machine from this station is in the completed history for this case
        # If yes, we assume the station is passed (for linear flow)
        is_station_completed = any(m in completed_resources for m in machines)
        
        if is_station_completed:
            continue

        if len(machines) == 1:
            station_terms.append(f"max(0, {machines[0]})")
        else:
            gateway_name = f"MACHINE_{activity}"
            if gateway_name not in p_start: continue
            
            start_p = p_start[gateway_name]
            machine_terms = []
            for i, machine in enumerate(machines):
                machine_terms.append(f"p{start_p + i}*{machine}")
            
            weighted_sum = " + ".join(machine_terms)
            station_terms.append(f"max(0, {weighted_sum})")
    
    if not station_terms:
        return "0" 
        
    return " + ".join(station_terms)

def generate_formulas_for_log(log_path, output_dir, min_prefix_length=2, max_prefix_length=20):
    base_name = os.path.splitext(os.path.basename(log_path))[0]
    dataset_formula_dir = os.path.join(output_dir, base_name)
    os.makedirs(dataset_formula_dir, exist_ok=True)
    
    print(f"Generating formulas for: {base_name}")
    try:
        df = pd.read_csv(log_path, sep=';')
    except:
        print("  Error reading log.")
        return

    activities = extract_activities_from_log(df)
    resource_map = extract_resources_from_log(df)
    
    # 1. READ CONFIG
    config_path = os.path.join(DATASET_PARAMS_DIR, f"{base_name}.json")
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        gateways = config.get("gateways", [])
        max_prefix_length = int(config.get("max_prefix_length", max_prefix_length))
    except:
        print("  Error reading config JSON.")
        return

    # 2. READ TARGET
    # target_path = os.path.join(TARGET_DIR, f"target_{base_name}.csv")
    # try:
    #     target_df = pd.read_csv(target_path)
    #     gateway_exits = {}
    #     for gateway in gateways:
    #         if gateway in target_df.columns:
    #             s = pd.to_numeric(target_df[gateway], errors='coerce')
    #             gateway_exits[gateway] = int(s[s != -1].nunique())
    #         else:
    #             gateway_exits[gateway] = 0
    # except:
    #     print("  Error reading target file.")
    #     return

    # 2. CALCULATE STABLE GATEWAY EXITS
    # We derive this from the resource_map to ensure p-indices are stable
    # regardless of whether a machine was used in this specific dataset.
    gateway_exits = {}
    for gateway in gateways:
        if gateway.startswith("MACHINE_"):
            act_name = gateway.replace("MACHINE_", "")
            if act_name in resource_map:
                gateway_exits[gateway] = len(resource_map[act_name])
            else:
                gateway_exits[gateway] = 0
        elif gateway.startswith("QC_"):
            gateway_exits[gateway] = 2  # QC always has 2 exits (Pass/Fail)
        else:
            gateway_exits[gateway] = 0

    # 3. BUILD P-MAPPING
    p_start = {}
    current_p = 1
    for gateway in gateways:
        p_start[gateway] = current_p
        current_p += gateway_exits[gateway]
    
    # 4. GENERATE CASE-SPECIFIC FORMULAS
    case_lengths = df.groupby('case_id').size()
    Lmax = int(case_lengths.max())
    actual_max_length = min(max_prefix_length, Lmax - 1)

    created_files = 0
    for prefix_len in range(min_prefix_length, actual_max_length + 1):
        valid_cases = case_lengths[case_lengths > prefix_len].index
        if len(valid_cases) == 0: continue
        
        formula_data = []
        
        # Get history for these cases at this prefix length
        current_slice = df[df['case_id'].isin(valid_cases)].groupby('case_id').head(prefix_len)
        
        for case_id in valid_cases:
            case_hist = current_slice[current_slice['case_id'] == case_id]
            completed_resources = set(case_hist['resource'].unique())
            
            dyn_formula = generate_dynamic_formula(activities, resource_map, p_start, completed_resources)
            
            cid_str = f"{case_id}_{prefix_len}" if prefix_len > min_prefix_length else str(case_id)
            formula_data.append({'case_id': cid_str, 'formula': dyn_formula})

        formula_df = pd.DataFrame(formula_data)
        formula_path = os.path.join(dataset_formula_dir, f"test_len_{prefix_len}.xes_formula.csv")
        formula_df.to_csv(formula_path, sep=';', index=False, header=False)
        created_files += 1

    print(f"  ✓ Created {created_files} dynamic formula files")
    return created_files

def main():
    log_files = sorted(glob(os.path.join(PROCESSED_LOGS_DIR, "*.csv")))

    if not log_files:
        print(f"No CSV files found in {PROCESSED_LOGS_DIR}")
        return

    print(f"Found {len(log_files)} logs in {PROCESSED_LOGS_DIR}")

    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    for log_path in log_files:
        generate_formulas_for_log(log_path, OUTPUT_BASE_DIR)

if __name__ == "__main__":
    main()