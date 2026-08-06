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
# method_name = "QT_LittlesLaw"
# outfile = os.path.join(home_dir, results_dir,
#                        "validation_QT_%s_%s.csv" % (dataset_ref, method_name))
# detailed_results_file = os.path.join(home_dir, detailed_results_dir,
#                        "validation_QT_%s_%s.csv" % (dataset_ref, method_name))

# # -----------------------------------------------------------------------------
# # Helper Functions
# # -----------------------------------------------------------------------------

# def estimate_window_from_training(train_df, case_id_col):
#     """
#     Estimate rolling window size using mean case sojourn time
#     computed from TRAINING DATA ONLY.
#     """
#     if 'remtime' in train_df.columns and 'timesincecasestart' in train_df.columns:
#         last_events = train_df.groupby(case_id_col).last()
#         sojourn_time = (
#             last_events['remtime'].astype(float) +
#             last_events['timesincecasestart'].astype(float)
#         )
#         return sojourn_time.mean()
#     else:
#         return 1.0


# def build_departure_times(train_df, case_id_col, timestamp_col):
#     """
#     Extract completion timestamps (TRAIN ONLY).
#     """
#     completed = (
#         train_df.groupby(case_id_col)[timestamp_col]
#         .max()
#         .sort_values()
#     )
#     return pd.to_numeric(completed).values


# def estimate_local_throughput(t, departure_times, window_size):
#     """
#     Estimate lambda(t) using only TRAIN departures.
#     """
#     lower_bound = t - window_size
#     count = np.sum((departure_times >= lower_bound) &
#                    (departure_times <= t))

#     return max(count / window_size, 1e-8)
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
#         data[dataset_manager.timestamp_col] = pd.to_numeric(data[dataset_manager.timestamp_col])
#     else:
#         data[dataset_manager.timestamp_col] = pd.to_datetime(data[dataset_manager.timestamp_col])
#     # --- FIX END ---

#     # 2. Train/Test Split
#     train, test = dataset_manager.split_data(data, train_ratio=0.8)
    
#     # 3. Compute Queueing Parameters
#     print("Computing Global Throughput (Little's Law)...")
#     window_size = estimate_window_from_training(train, dataset_manager.case_id_col)
#     departure_times = build_departure_times(train, dataset_manager.case_id_col, dataset_manager.timestamp_col)
#     print(f"  Window size (W_train): {window_size:.2f} seconds")

#     # 4. Evaluation Loop
#     min_prefix_length = 2
#     max_prefix_length = dataset_manager.max_prefix_length
    
#     dt_test_prefixes = dataset_manager.generate_prefix_data(test, min_prefix_length, max_prefix_length)
#     prefix_lengths_test = dt_test_prefixes.groupby(dataset_manager.case_id_col).size()
#     case_initial_prediction = {}

#     for nr_events in range(min_prefix_length, max_prefix_length + 1):
#         relevant_cases_nr_events = prefix_lengths_test[prefix_lengths_test == nr_events].index
#         if len(relevant_cases_nr_events) == 0:
#             break

#         dt_test_nr_events = dataset_manager.get_relevant_data_by_indexes(dt_test_prefixes, relevant_cases_nr_events)
        
#         current_state = dt_test_nr_events.groupby(dataset_manager.case_id_col).last().reset_index()
        
#         actual_remtime = current_state['remtime'].astype(float).values
#         elapsed_time = current_state['timesincecasestart'].astype(float).values
#         case_ids = current_state[dataset_manager.case_id_col].values
        
#         # Get WIP (Work In Progress)
#         wip = current_state['open_cases'].astype(float).values
#         wip = np.maximum(wip, 1.0)
        
#         # Add this instead:
#         current_timestamps = pd.to_numeric(current_state[dataset_manager.timestamp_col]).values

#         pred_remtime = []
#         for i, t in enumerate(current_timestamps):
#             case_id = case_ids[i]
            
#             if case_id not in case_initial_prediction:
#                 # First time we see this case - compute and lock in W
#                 local_lambda = estimate_local_throughput(t, departure_times, window_size)
#                 W = wip[i] / local_lambda
#                 case_initial_prediction[case_id] = W
            
#             # Always use the locked-in W, just subtract current elapsed time
#             W_locked = case_initial_prediction[case_id]
#             rem = max(W_locked - elapsed_time[i], 0)
#             pred_remtime.append(rem)

#         pred_remtime = np.array(pred_remtime)
        
#         # 6. Save Results
#         current_results = pd.DataFrame({
#             "method": method_name,
#             "cls": "QT_LittlesLaw",
#             "nr_events": nr_events,
#             "predicted": pred_remtime,
#             "actual": actual_remtime,
#             "case_id": case_ids
#         })
#         detailed_results = pd.concat([detailed_results, current_results], axis=0)

#         mae = mean_absolute_error(actual_remtime, pred_remtime)
#         rmse = np.sqrt(mean_squared_error(actual_remtime, pred_remtime))
        
#         fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "QT_LittlesLaw", nr_events, "mae", mae, len(actual_remtime)))
#         fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "QT_LittlesLaw", nr_events, "rmse", rmse, len(actual_remtime)))

# detailed_results.to_csv(detailed_results_file, sep=";", index=False)
# print(f"Done. Results saved to {outfile}")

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

# --- Folders matched to LL Code 1 ---
logs_dir = r"F:\Phan_KLU\simulrerun260619\out\251110\event_logs_processed_UNIFORM"
#results_dir = "results/validation/"
results_dir = "results/validation_cycletime/"
#detailed_results_dir = "results/detailed/"
detailed_results_dir = "results/detailed_cycletime/"

method_name = "QT_LittlesLaw"
outfile = os.path.join(home_dir, results_dir,
                       "validation_QT_%s_%s.csv" % (dataset_ref, method_name))
detailed_results_file = os.path.join(home_dir, detailed_results_dir,
                       "validation_QT_%s_%s.csv" % (dataset_ref, method_name))

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

def calculate_wip_locally(df, case_id_col, timestamp_col):
    """
    Computes open_cases (WIP) for every event by tracking
    arrivals and departures across the full timeline.

    Returns:
        (df_with_open_cases, wip_timeline)
        wip_timeline is the (time, wip) step function: one row per change
        point, where n(t) = wip for t in [time_k, time_{k+1}).
    """
    temp_df = df.copy()
    case_bounds = temp_df.groupby(case_id_col)[timestamp_col].agg(['min', 'max']).reset_index()
    starts = pd.DataFrame({'time': case_bounds['min'], 'type': 1})
    ends = pd.DataFrame({'time': case_bounds['max'], 'type': -1})
    timeline = pd.concat([starts, ends]).sort_values('time')
    timeline['wip'] = timeline['type'].cumsum()
    temp_df = temp_df.sort_values(timestamp_col)
    temp_df = pd.merge_asof(temp_df, timeline[['time', 'wip']],
                            left_on=timestamp_col, right_on='time',
                            direction='backward')
    return (temp_df.rename(columns={'wip': 'open_cases'}),
            timeline[['time', 'wip']].reset_index(drop=True))


def time_weighted_L(timeline, a, b):
    """
    Time-average of n(t) over [a, b]  ->  L = A / T  (Little 2011, sec 2.1.4).

    Each WIP level is weighted by how long it lasts (seconds), not by how many
    events fell in it, removing the event-density bias of a plain row-mean.

    timeline: sorted DataFrame with columns ['time', 'wip'] (numeric 'time'),
    where n(t) = wip for t in [time_k, time_{k+1}).
    """
    if b <= a:
        return 0.0
    seg = timeline[timeline['time'] <= b]
    if seg.empty:
        return 0.0
    times = seg['time'].values
    levels = seg['wip'].values
    starts = np.maximum(times, a)
    ends = np.minimum(np.append(times[1:], b), b)
    durations = np.clip(ends - starts, 0.0, None)
    return float(np.sum(levels * durations) / (b - a))


def estimate_window_from_training(train_df, case_id_col):
    """
    Estimate rolling window size using mean case sojourn time
    computed from TRAINING DATA ONLY.
    """
    if 'remtime' in train_df.columns and 'timesincecasestart' in train_df.columns:
        last_events = train_df.groupby(case_id_col).last()
        sojourn_time = (
            last_events['remtime'].astype(float) +
            last_events['timesincecasestart'].astype(float)
        )
        return sojourn_time.mean()
    else:
        return 1.0


def build_departure_times(df, case_id_col, timestamp_col):
    """
    Extract completion timestamps from a given dataframe.
    """
    completed = (
        df.groupby(case_id_col)[timestamp_col]
        .max()
        .sort_values()
    )
    return pd.to_numeric(completed).values


def estimate_local_throughput(t, departure_times, window_size):
    """
    Estimate lambda(t) using departures in [t - window_size, t].
    """
    lower_bound = t - window_size
    count = np.sum((departure_times >= lower_bound) &
                   (departure_times <= t))
    return max(count / window_size, 1e-8)


def get_original_case_id(case_id):
    """
    Strips the prefix suffix added by generate_prefix_data.
    e.g. 'Case1_3' -> 'Case1', 'case_123_4' -> 'case_123'
    Safe for case IDs that contain underscores.
    """
    return re.sub(r'_\d+$', '', str(case_id))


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

    if dataset_ref.startswith('FIFO_EXP') or dataset_ref.startswith('mupromac'):
        data[dataset_manager.timestamp_col] = pd.to_numeric(data[dataset_manager.timestamp_col])
    else:
        data[dataset_manager.timestamp_col] = pd.to_datetime(data[dataset_manager.timestamp_col])

    # 2. Compute WIP locally (DatasetManager does not provide open_cases)
    #    Now also returns the (time, wip) step function for time-weighted L.
    print("Calculating WIP...")
    data, wip_timeline = calculate_wip_locally(
        data, dataset_manager.case_id_col, dataset_manager.timestamp_col)

    # Convert timeline times to numeric so they compare against numeric t.
    wip_timeline['time'] = pd.to_numeric(wip_timeline['time'])

    # 3. Train/Test Split
    train, test = dataset_manager.split_data(data, train_ratio=0.8)

    # 4. Compute window size from training data only
    print("Computing queueing parameters from training data (Little's Law)...")
    window_size = estimate_window_from_training(train, dataset_manager.case_id_col)
    print(f"  Window size (W_train): {window_size:.2f} seconds")

    # 5. Build combined history for consistent lambda computation
    # No leakage: at prediction time t we only look backwards
    all_history = pd.concat([train, test]).sort_values(dataset_manager.timestamp_col)
    all_history[dataset_manager.timestamp_col] = pd.to_numeric(all_history[dataset_manager.timestamp_col])
    departure_times = build_departure_times(all_history, dataset_manager.case_id_col, dataset_manager.timestamp_col)

    # 6. Evaluation Loop
    min_prefix_length = 2
    max_prefix_length = dataset_manager.max_prefix_length

    dt_test_prefixes = dataset_manager.generate_prefix_data(test, min_prefix_length, max_prefix_length)
    prefix_lengths_test = dt_test_prefixes.groupby(dataset_manager.case_id_col).size()

    # Dictionary to lock in W at first seen prefix, keyed on original case ID
    case_initial_prediction = {}

    for nr_events in range(min_prefix_length, max_prefix_length + 1):
        relevant_cases_nr_events = prefix_lengths_test[prefix_lengths_test == nr_events].index
        if len(relevant_cases_nr_events) == 0:
            break

        dt_test_nr_events = dataset_manager.get_relevant_data_by_indexes(dt_test_prefixes, relevant_cases_nr_events)
        current_state = dt_test_nr_events.groupby(dataset_manager.case_id_col).last().reset_index()

        actual_remtime = current_state['remtime'].astype(float).values
        elapsed_time = current_state['timesincecasestart'].astype(float).values
        case_ids = current_state[dataset_manager.case_id_col].values
        current_timestamps = pd.to_numeric(current_state[dataset_manager.timestamp_col]).values

        # 7. Make Predictions
        pred_remtime = []
        pred_total_list = []                          # ADD
        for i, t in enumerate(current_timestamps):
            # Strip prefix suffix to get original case ID for lock-in
            original_id = get_original_case_id(case_ids[i])

            if original_id not in case_initial_prediction:
                # Local throughput lambda over [t - window_size, t]
                local_lambda = estimate_local_throughput(t, departure_times, window_size)

                # Time-weighted average L over the SAME window (Little's Law: L = A/T)
                avg_l = time_weighted_L(wip_timeline, t - window_size, t)
                avg_l = max(avg_l, 1.0)

                # Little's Law (OM form): W = L / lambda = WIP / TH, locked in at case start
                W = avg_l / local_lambda
                case_initial_prediction[original_id] = W

            # Always use locked-in W, subtract current elapsed time
            W_locked = case_initial_prediction[original_id]
            pred_total_list.append(W_locked)          # ADD
            rem = max(W_locked - elapsed_time[i], 0)
            pred_remtime.append(rem)

        pred_remtime = np.array(pred_remtime)

        # 8. Save Results
        current_results = pd.DataFrame({
            "method": method_name,
            "cls": "QT_LittlesLaw",
            "nr_events": nr_events,
            "predicted": pred_remtime,
            "predicted_total": np.array(pred_total_list),      # ADD
            "actual": actual_remtime,
            "actual_total": actual_remtime + elapsed_time,     # ADD
            "case_id": case_ids
        })
        detailed_results = pd.concat([detailed_results, current_results], axis=0)

        mae = mean_absolute_error(actual_remtime, pred_remtime)
        rmse = np.sqrt(mean_squared_error(actual_remtime, pred_remtime))

        fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "QT_LittlesLaw", nr_events, "mae", mae, len(actual_remtime)))
        fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, "QT_LittlesLaw", nr_events, "rmse", rmse, len(actual_remtime)))

detailed_results.to_csv(detailed_results_file, sep=";", index=False)
print(f"Done. Results saved to {outfile}")