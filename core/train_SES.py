# import os
# from sys import argv
# import numpy as np
# import pandas as pd
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# from DatasetManager import DatasetManager

# # -----------------------------------------------------------------------------
# # Configuration
# # -----------------------------------------------------------------------------
# train_file = argv[1]
# # Arguments for compatibility
# bucket_method = argv[2] 
# cls_encoding = argv[3]
# cls_method = argv[4]
# n_min_cases_in_bucket = int(argv[5])

# dataset_ref = os.path.splitext(train_file)[0]

# if os.name == 'nt':
#     home_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# else:
#     home_dirs = os.environ['PYTHONPATH'].split(":")
#     home_dir = home_dirs[0]

# logs_dir = "logdata579/"
# results_dir = "results579/validation/"
# detailed_results_dir = "results579/detailed/"

# # Output filenames
# method_name = "SES_Alpha01_continuous"
# outfile = os.path.join(home_dir, results_dir,
#                        "validation_SES_%s_%s.csv" % (dataset_ref, method_name))
# detailed_results_file = os.path.join(home_dir, detailed_results_dir,
#                        "validation_SES_%s_%s.csv" % (dataset_ref, method_name))

# # SES Parameter
# ALPHA = 0.1 

# # -----------------------------------------------------------------------------
# # Helper Functions
# # -----------------------------------------------------------------------------

# def calculate_online_ses(data_df, case_id_col, timestamp_col):
#     """
#     Calculates Simple Exponential Smoothing (SES) with fixed Alpha.
#     """
    
#     # 1. Prepare Data: Calculate Cycle Time (Duration) for ALL cases
#     cases = data_df.groupby(case_id_col).agg(
#         start_time=(timestamp_col, 'min'),
#         end_time=(timestamp_col, 'max')
#     ).reset_index()

#     cases['duration'] = cases['end_time'] - cases['start_time']
    
#     # 2. Sort by End Time
#     completed_stream = cases[['case_id', 'end_time', 'duration']].copy()
#     completed_stream = completed_stream.sort_values('end_time')
    
#     # 3. Apply SES Formula
#     completed_stream['ses_forecast'] = completed_stream['duration'].ewm(
#         alpha=ALPHA, 
#         adjust=False
#     ).mean()
    
#     # 4. Map Forecasts to Future Cases
#     target_cases = cases[[case_id_col, 'start_time']].copy()
#     target_cases = target_cases.sort_values('start_time')
    
#     predictions = pd.merge_asof(
#         target_cases,
#         completed_stream[['end_time', 'ses_forecast']],
#         left_on='start_time',
#         right_on='end_time',
#         direction='backward',
#         allow_exact_matches=False 
#     )
    
#     # Fill NaN for the very first cases
#     global_mean = cases['duration'].mean()
#     predictions['ses_forecast'] = predictions['ses_forecast'].fillna(global_mean)
    
#     return predictions.set_index(case_id_col)['ses_forecast'].to_dict()

# # -----------------------------------------------------------------------------
# # Main Execution
# # -----------------------------------------------------------------------------
# detailed_results = pd.DataFrame()

# with open(outfile, 'w') as fout:
#     fout.write("%s,%s,%s,%s,%s,%s,%s\n" % ("dataset", "method", "cls", "nr_events", "metric", "score", "nr_cases"))

#     # 1. Load Data
#     print(f"Loading {dataset_ref}...")
#     dataset_manager = DatasetManager(dataset_ref)
    
#     dtypes = {col: "str" for col in dataset_manager.dynamic_cat_cols + dataset_manager.static_cat_cols +
#               [dataset_manager.case_id_col, dataset_manager.timestamp_col]}
#     for col in dataset_manager.dynamic_num_cols + dataset_manager.static_num_cols:
#         dtypes[col] = "float"

#     data = pd.read_csv(os.path.join(home_dir, logs_dir, train_file), sep=";", dtype=dtypes)

#     # --- FIX START: Handle Timestamp Types Correctly ---
#     if dataset_ref.startswith('FIFO_EXP') or dataset_ref.startswith('mupromac'):
#         # Force conversion to numeric (float) because they might be loaded as strings
#         data[dataset_manager.timestamp_col] = pd.to_numeric(data[dataset_manager.timestamp_col])
#     else:
#         # Standard Datetime parsing
#         data[dataset_manager.timestamp_col] = pd.to_datetime(data[dataset_manager.timestamp_col])
#     # --- FIX END ---

#     # 2. Train/Test Split
#     train, test = dataset_manager.split_data(data, train_ratio=0.8)
    
#     # 3. Compute SES Forecasts
#     print(f"Computing SES (Alpha={ALPHA})...")
#     forecast_map = calculate_online_ses(
#         data, 
#         dataset_manager.case_id_col, 
#         dataset_manager.timestamp_col
#     )
    
#     # 4. Evaluation Loop
#     min_prefix_length = 2
#     max_prefix_length = dataset_manager.max_prefix_length
    
#     dt_test_prefixes = dataset_manager.generate_prefix_data(test, min_prefix_length, max_prefix_length)
#     prefix_lengths_test = dt_test_prefixes.groupby(dataset_manager.case_id_col).size()

#     for nr_events in range(min_prefix_length, max_prefix_length + 1):
#         relevant_cases_nr_events = prefix_lengths_test[prefix_lengths_test == nr_events].index
#         if len(relevant_cases_nr_events) == 0:
#             break

#         dt_test_nr_events = dataset_manager.get_relevant_data_by_indexes(dt_test_prefixes, relevant_cases_nr_events)
        
#         current_state = dt_test_nr_events.groupby(dataset_manager.case_id_col).last().reset_index()
        
#         actual_remtime = current_state['remtime'].astype(float).values
#         elapsed_time = current_state['timesincecasestart'].astype(float).values
#         case_ids = current_state[dataset_manager.case_id_col].values
        
#         # 5. Make Predictions
#         pred_remtime = []
#         for cid, elapsed in zip(case_ids, elapsed_time):
#             pred_total = forecast_map.get(cid, 0)
#             rem = pred_total - elapsed
#             if rem < 0: rem = 0
#             pred_remtime.append(rem)
            
#         pred_remtime = np.array(pred_remtime)

#         # 6. Save Results
#         current_results = pd.DataFrame({
#             "method": method_name,
#             "cls": "SES_Alpha01",
#             "nr_events": nr_events,
#             "predicted": pred_remtime,
#             "actual": actual_remtime,
#             "case_id": case_ids
#         })
#         detailed_results = pd.concat([detailed_results, current_results], axis=0)

#         mae = mean_absolute_error(actual_remtime, pred_remtime)
#         rmse = np.sqrt(mean_squared_error(actual_remtime, pred_remtime))
        
#         fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "SES_Alpha01_continuous", nr_events, "mae", mae, len(actual_remtime)))
#         fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "SES_Alpha01_continuous", nr_events, "rmse", rmse, len(actual_remtime)))

# detailed_results.to_csv(detailed_results_file, sep=";", index=False)
# print(f"Done. Results saved to {outfile}")

'''import os
from sys import argv
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from DatasetManager import DatasetManager

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
train_file = argv[1]
# Arguments for compatibility
bucket_method = argv[2] 
cls_encoding = argv[3]
cls_method = argv[4]
n_min_cases_in_bucket = int(argv[5])

dataset_ref = os.path.splitext(train_file)[0]

if os.name == 'nt':
    home_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:
    home_dirs = os.environ['PYTHONPATH'].split(":")
    home_dir = home_dirs[0]

logs_dir = "logdata/"
results_dir = "results/validation/"
detailed_results_dir = "results/detailed/"

# Output filenames
method_name = "SES_Alpha01"
outfile = os.path.join(home_dir, results_dir,
                       "validation_SES_%s_%s.csv" % (dataset_ref, method_name))
detailed_results_file = os.path.join(home_dir, detailed_results_dir,
                       "validation_SES_%s_%s.csv" % (dataset_ref, method_name))

# SES Parameter
ALPHA = 0.1 

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

def calculate_frozen_ses(train_df, case_id_col, timestamp_col):
    """
    Calculates a FROZEN SES estimate using ONLY training data.
    
    This is a proper "train once, deploy" baseline:
    - Computes exponential smoothing on training case durations
    - Returns the final smoothed value as the frozen estimate
    - No leakage from test data
    
    Returns:
        frozen_estimate: The final SES value from training (used for all test cases)
        global_mean: Fallback value (mean of training durations)
    """
    # 1. Compute duration for each TRAINING case
    train_cases = train_df.groupby(case_id_col).agg(
        start_time=(timestamp_col, 'min'),
        end_time=(timestamp_col, 'max')
    ).reset_index()
    train_cases['duration'] = train_cases['end_time'] - train_cases['start_time']
    
    # 2. Sort by completion time (end_time) - this is the order SES would see them
    completed_stream = train_cases.sort_values('end_time')
    
    # 3. Apply SES formula: S_t = alpha * Y_t + (1-alpha) * S_{t-1}
    ses_values = completed_stream['duration'].ewm(alpha=ALPHA, adjust=False).mean()
    
    # 4. The FINAL SES value becomes our frozen estimate for all test cases
    frozen_estimate = ses_values.iloc[-1]
    global_mean = train_cases['duration'].mean()
    
    print(f"  Training cases: {len(train_cases)}")
    print(f"  Mean duration: {global_mean:.2f}")
    print(f"  Frozen SES estimate: {frozen_estimate:.2f}")
    
    return frozen_estimate, global_mean

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
detailed_results = pd.DataFrame()

with open(outfile, 'w') as fout:
    fout.write("%s,%s,%s,%s,%s,%s,%s\n" % ("dataset", "method", "cls", "nr_events", "metric", "score", "nr_cases"))

    # 1. Load Data
    print(f"Loading {dataset_ref}...")
    dataset_manager = DatasetManager(dataset_ref)
    
    dtypes = {col: "str" for col in dataset_manager.dynamic_cat_cols + dataset_manager.static_cat_cols +
              [dataset_manager.case_id_col, dataset_manager.timestamp_col]}
    for col in dataset_manager.dynamic_num_cols + dataset_manager.static_num_cols:
        dtypes[col] = "float"

    data = pd.read_csv(os.path.join(home_dir, logs_dir, train_file), sep=";", dtype=dtypes)

    # --- Handle Timestamp Types ---
    if dataset_ref.startswith('FIFO_EXP') or dataset_ref.startswith('mupromac'):
        data[dataset_manager.timestamp_col] = pd.to_numeric(data[dataset_manager.timestamp_col])
    else:
        data[dataset_manager.timestamp_col] = pd.to_datetime(data[dataset_manager.timestamp_col])

    # 2. Train/Test Split
    train, test = dataset_manager.split_data(data, train_ratio=0.8)
    
    # 3. Compute FROZEN SES Estimate (from training data ONLY)
    # =========================================================
    # FIX: Use `train` instead of `data` to avoid leakage
    # All test cases will use this single frozen estimate
    # =========================================================
    print(f"Computing Frozen SES (Alpha={ALPHA}) from training data only...")
    frozen_ses_estimate, global_mean = calculate_frozen_ses(
        train,  # FIXED: was `data`, now `train`
        dataset_manager.case_id_col, 
        dataset_manager.timestamp_col
    )
    
    # 4. Evaluation Loop
    min_prefix_length = 2
    max_prefix_length = dataset_manager.max_prefix_length
    
    dt_test_prefixes = dataset_manager.generate_prefix_data(test, min_prefix_length, max_prefix_length)
    prefix_lengths_test = dt_test_prefixes.groupby(dataset_manager.case_id_col).size()

    for nr_events in range(min_prefix_length, max_prefix_length + 1):
        relevant_cases_nr_events = prefix_lengths_test[prefix_lengths_test == nr_events].index
        if len(relevant_cases_nr_events) == 0:
            break

        dt_test_nr_events = dataset_manager.get_relevant_data_by_indexes(dt_test_prefixes, relevant_cases_nr_events)
        
        current_state = dt_test_nr_events.groupby(dataset_manager.case_id_col).last().reset_index()
        
        actual_remtime = current_state['remtime'].astype(float).values
        elapsed_time = current_state['timesincecasestart'].astype(float).values
        case_ids = current_state[dataset_manager.case_id_col].values
        
        # 5. Make Predictions
        # All test cases use the SAME frozen estimate
        pred_remtime = []
        for cid, elapsed in zip(case_ids, elapsed_time):
            # Use frozen estimate for ALL test cases (no per-case lookup needed)
            pred_total = frozen_ses_estimate
            rem = pred_total - elapsed
            if rem < 0: 
                rem = 0
            pred_remtime.append(rem)
            
        pred_remtime = np.array(pred_remtime)

        # 6. Save Results
        current_results = pd.DataFrame({
            "method": method_name,
            "cls": "SES_Alpha01",
            "nr_events": nr_events,
            "predicted": pred_remtime,
            "actual": actual_remtime,
            "case_id": case_ids
        })
        detailed_results = pd.concat([detailed_results, current_results], axis=0)

        mae = mean_absolute_error(actual_remtime, pred_remtime)
        rmse = np.sqrt(mean_squared_error(actual_remtime, pred_remtime))
        
        fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "SES_Alpha01", nr_events, "mae", mae, len(actual_remtime)))
        fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "SES_Alpha01", nr_events, "rmse", rmse, len(actual_remtime)))

detailed_results.to_csv(detailed_results_file, sep=";", index=False)
print(f"Done. Results saved to {outfile}")'''

import os
import re
from sys import argv
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from DatasetManager import DatasetManager

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
train_file = argv[1]
# Arguments for compatibility
bucket_method = argv[2]
cls_encoding = argv[3]
cls_method = argv[4]
n_min_cases_in_bucket = int(argv[5])

dataset_ref = os.path.splitext(train_file)[0]

if os.name == 'nt':
    home_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:
    home_dirs = os.environ['PYTHONPATH'].split(":")
    home_dir = home_dirs[0]

logs_dir = r"F:\Phan_KLU\simulrerun260619\out\251110\event_logs_processed_UNIFORM"
results_dir = "results/validation_cycletime/"
#results_dir = "results/validation/"
#detailed_results_dir = "results/detailed/"
detailed_results_dir = "results/detailed_cycletime/"

# Output filenames
method_name = "SES_Alpha01_continuous"
outfile = os.path.join(home_dir, results_dir,
                       "validation_SES_%s_%s.csv" % (dataset_ref, method_name))
detailed_results_file = os.path.join(home_dir, detailed_results_dir,
                       "validation_SES_%s_%s.csv" % (dataset_ref, method_name))

# SES Parameter
ALPHA = 0.1

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

def get_original_case_id(case_id):
    """
    Strips the prefix suffix added by generate_prefix_data.
    e.g. 'Case1_3' -> 'Case1', 'case_123_4' -> 'case_123'
    No-op for un-suffixed IDs; safe for case IDs that contain underscores.
    Matches the lock-in key normalization used in the LL baseline so the
    two methods are compared on the same footing.
    """
    return re.sub(r'_\d+$', '', str(case_id))


def calculate_online_ses(data_df, case_id_col, timestamp_col):
    """
    Calculates Simple Exponential Smoothing (SES) with fixed Alpha.

    Online / backward: a case is forecast only from cases that COMPLETED
    before it started (merge_asof, direction='backward',
    allow_exact_matches=False). Keys are ORIGINAL case IDs.
    """

    # 1. Prepare Data: Calculate Cycle Time (Duration) for ALL cases
    cases = data_df.groupby(case_id_col).agg(
        start_time=(timestamp_col, 'min'),
        end_time=(timestamp_col, 'max')
    ).reset_index()

    cases['duration'] = cases['end_time'] - cases['start_time']

    # 2. Sort by End Time
    completed_stream = cases[[case_id_col, 'end_time', 'duration']].copy()
    completed_stream = completed_stream.sort_values('end_time')

    # 3. Apply SES Formula
    completed_stream['ses_forecast'] = completed_stream['duration'].ewm(
        alpha=ALPHA,
        adjust=False
    ).mean()

    # 4. Map Forecasts to Future Cases
    target_cases = cases[[case_id_col, 'start_time']].copy()
    target_cases = target_cases.sort_values('start_time')

    predictions = pd.merge_asof(
        target_cases,
        completed_stream[['end_time', 'ses_forecast']],
        left_on='start_time',
        right_on='end_time',
        direction='backward',
        allow_exact_matches=False
    )

    # Fill NaN for the very first cases
    global_mean = cases['duration'].mean()
    predictions['ses_forecast'] = predictions['ses_forecast'].fillna(global_mean)

    return predictions.set_index(case_id_col)['ses_forecast'].to_dict()

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
detailed_results = pd.DataFrame()

with open(outfile, 'w') as fout:
    fout.write("%s,%s,%s,%s,%s,%s,%s\n" % ("dataset", "method", "cls", "nr_events", "metric", "score", "nr_cases"))

    # 1. Load Data
    print(f"Loading {dataset_ref}...")
    dataset_manager = DatasetManager(dataset_ref)

    dtypes = {col: "str" for col in dataset_manager.dynamic_cat_cols + dataset_manager.static_cat_cols +
              [dataset_manager.case_id_col, dataset_manager.timestamp_col]}
    for col in dataset_manager.dynamic_num_cols + dataset_manager.static_num_cols:
        dtypes[col] = "float"

    data = pd.read_csv(os.path.join(home_dir, logs_dir, train_file), sep=";", dtype=dtypes)

    # --- FIX START: Handle Timestamp Types Correctly ---
    if dataset_ref.startswith('FIFO_EXP') or dataset_ref.startswith('mupromac'):
        # Force conversion to numeric (float) because they might be loaded as strings
        data[dataset_manager.timestamp_col] = pd.to_numeric(data[dataset_manager.timestamp_col])
    else:
        # Standard Datetime parsing
        data[dataset_manager.timestamp_col] = pd.to_datetime(data[dataset_manager.timestamp_col])
    # --- FIX END ---

    # 2. Train/Test Split
    train, test = dataset_manager.split_data(data, train_ratio=0.8)

    # 3. Compute SES Forecasts (keyed on original case IDs)
    print(f"Computing SES (Alpha={ALPHA})...")
    forecast_map = calculate_online_ses(
        data,
        dataset_manager.case_id_col,
        dataset_manager.timestamp_col
    )

    # 4. Evaluation Loop
    min_prefix_length = 2
    max_prefix_length = dataset_manager.max_prefix_length

    dt_test_prefixes = dataset_manager.generate_prefix_data(test, min_prefix_length, max_prefix_length)
    prefix_lengths_test = dt_test_prefixes.groupby(dataset_manager.case_id_col).size()

    for nr_events in range(min_prefix_length, max_prefix_length + 1):
        relevant_cases_nr_events = prefix_lengths_test[prefix_lengths_test == nr_events].index
        if len(relevant_cases_nr_events) == 0:
            break

        dt_test_nr_events = dataset_manager.get_relevant_data_by_indexes(dt_test_prefixes, relevant_cases_nr_events)

        current_state = dt_test_nr_events.groupby(dataset_manager.case_id_col).last().reset_index()

        actual_remtime = current_state['remtime'].astype(float).values
        elapsed_time = current_state['timesincecasestart'].astype(float).values
        case_ids = current_state[dataset_manager.case_id_col].values

        # 5. Make Predictions
        pred_remtime = []
        pred_total_list = []                      # ADD
        for cid, elapsed in zip(case_ids, elapsed_time):
            # Strip prefix suffix so the lookup matches the original-ID keys
            # of forecast_map (no-op if IDs are not suffixed).
            original_id = get_original_case_id(cid)
            pred_total = forecast_map.get(original_id, 0)
            pred_total_list.append(pred_total)    # ADD
            rem = pred_total - elapsed
            if rem < 0:
                rem = 0
            pred_remtime.append(rem)

        pred_remtime = np.array(pred_remtime)

        # 6. Save Results
        current_results = pd.DataFrame({
            "method": method_name,
            "cls": "SES_Alpha01",
            "nr_events": nr_events,
            "predicted": pred_remtime,
            "predicted_total": np.array(pred_total_list), 
            "actual": actual_remtime,
            "actual_total": actual_remtime + elapsed_time, 
            "case_id": case_ids
        })
        detailed_results = pd.concat([detailed_results, current_results], axis=0)

        mae = mean_absolute_error(actual_remtime, pred_remtime)
        rmse = np.sqrt(mean_squared_error(actual_remtime, pred_remtime))

        fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "SES_Alpha01_continuous", nr_events, "mae", mae, len(actual_remtime)))
        fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "SES_Alpha01_continuous", nr_events, "rmse", rmse, len(actual_remtime)))

detailed_results.to_csv(detailed_results_file, sep=";", index=False)
print(f"Done. Results saved to {outfile}")