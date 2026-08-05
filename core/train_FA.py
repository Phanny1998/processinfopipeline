import os
import pickle
from sys import argv

import numpy as np
from numpy import array
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline, FeatureUnion

import BucketFactory
import ClassifierFactory
import EncoderFactory
from DatasetManager import DatasetManager

def get_stable_gateway_exits(log_path, label_cat_cols):
    # Read log to get structure
    df = pd.read_csv(log_path, sep=';')
    resource_map = {}
    for activity in df['activity'].unique():
        resources = sorted(df[df['activity'] == activity]['resource'].unique())
        resource_map[activity] = resources
    
    exits = {}
    for gateway in label_cat_cols:
        if gateway.startswith("MACHINE_"):
            act_name = gateway.replace("MACHINE_", "")
            # Count resources in log
            exits[gateway] = len(resource_map.get(act_name, []))
        elif gateway.startswith("QC_"):
            exits[gateway] = 2
        else:
            exits[gateway] = 0
    return exits

train_file = argv[1]
bucket_method = argv[2]
cls_encoding = argv[3]
cls_method = argv[4]
n_min_cases_in_bucket = int(argv[5])
optimization_type = argv[6] 

dataset_ref = os.path.splitext(train_file)[0]

if os.name == 'nt':  # Windows
    home_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:  # Linux/Mac
    home_dirs = os.environ['PYTHONPATH'].split(":")
    home_dir = home_dirs[0]

logs_dir = r"F:\Phan_KLU\simulrerun260619\out\251110\event_logs_processed_UNIFORM"
training_params_dir = "core/training_params/"
results_dir = "results/validation/"
detailed_results_dir = "results/detailed/"
pickles_dir = "pkl/"
formula_dir = "formulas/"

params_path = os.path.join(home_dir, training_params_dir, "%s.json" % dataset_ref)
if not os.path.exists(params_path):
    print(f"WARNING: Params file not found at {params_path}")
    best_params = pd.Series()
else:
    best_params = pd.read_json(params_path, typ="series")

encoding_dict = {
    "laststate": ["static", "last"],
    "agg": ["static", "agg"],
    "index": ["static", "index"],
    "combined": ["static", "last", "agg"]}

method_name = "%s_%s" % (bucket_method, cls_encoding)
methods = encoding_dict[cls_encoding]

outfile = os.path.join(home_dir, results_dir, "validation_%s_%s_%s_%s_%s.csv" % (optimization_type, dataset_ref, method_name, cls_method, n_min_cases_in_bucket))
detailed_results_file = os.path.join(home_dir, detailed_results_dir, "validation_%s_%s_%s_%s_%s.csv" % (optimization_type, dataset_ref, method_name, cls_method, n_min_cases_in_bucket))

random_state = 22
fillna = True

# --- MAIN PART ---
detailed_results = pd.DataFrame()
with open(outfile, 'w') as fout:
    fout.write("%s,%s,%s,%s,%s,%s,%s\n" % ("dataset", "method", "cls", "nr_events", "metric", "score", "nr_cases"))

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

    train_, test = dataset_manager.split_data(data, train_ratio=0.8)
    
    min_prefix_length = 2
    max_prefix_length = dataset_manager.max_prefix_length
    del data

    dt_test_prefixes = dataset_manager.generate_prefix_data(test, min_prefix_length, max_prefix_length)

    target_path = os.path.join(home_dir, logs_dir, "target/target_%s" % train_file)
    target_df_ = pd.read_csv(target_path, dtype={'%s' % dataset_manager.case_id_col: str})

    # gateway_exits = {}
    # for gateway in dataset_manager.label_cat_cols:
    #     s = pd.to_numeric(target_df_[gateway], errors='coerce')
    #     gateway_exits[gateway] = s[s != -1].nunique()
    log_path = os.path.join(home_dir, logs_dir, train_file)
    gateway_exits = get_stable_gateway_exits(log_path, dataset_manager.label_cat_cols)
    
    # --- TRAINING ---
    model_training_required = True
    if model_training_required:
        for label_col in dataset_manager.label_cat_cols + dataset_manager.label_num_cols:
            if label_col in dataset_manager.label_cat_cols:
                mode = "class"
            elif label_col in dataset_manager.label_num_cols:
                mode = "regr"

            target_df = target_df_[[dataset_manager.case_id_col, label_col]]
            train = train_.groupby(dataset_manager.case_id_col, as_index=False).apply(dataset_manager.add_target, target_df, label_col)
            train = train[train[label_col] != -1]

            dt_train_prefixes = dataset_manager.generate_prefix_data(train, min_prefix_length, max_prefix_length)
            
            bucketer_args = {'case_id_col': dataset_manager.case_id_col}
            cls_encoder_args = {'case_id_col': dataset_manager.case_id_col,
                                'static_cat_cols': dataset_manager.static_cat_cols,
                                'static_num_cols': dataset_manager.static_num_cols,
                                'dynamic_cat_cols': dataset_manager.dynamic_cat_cols,
                                'dynamic_num_cols': dataset_manager.dynamic_num_cols,
                                'fillna': fillna}

            bucketer = BucketFactory.get_bucketer(bucket_method, **bucketer_args)
            bucket_assignments_train = bucketer.fit_predict(dt_train_prefixes)

            pipelines = {}
            key_id = label_col if optimization_type == "FA" else "remtime2"

            for bucket in set(bucket_assignments_train):
                try:
                    if bucket_method == "prefix":
                        cls_args = best_params[key_id][method_name][cls_method][u'%s' % bucket]
                    else:
                        cls_args = best_params[key_id][method_name][cls_method]
                except:
                    cls_args = {'n_estimators': 100} # Fallback

                cls_args['mode'] = mode
                cls_args['random_state'] = random_state
                cls_args['min_cases_for_training'] = n_min_cases_in_bucket
                # --- ADD GPU ACCELERATION HERE ---
                #cls_args['tree_method'] = 'hist' 
                #cls_args['device'] = 'cuda'
                cls_args['n_jobs'] = 4
                
                relevant_cases_bucket = dataset_manager.get_indexes(dt_train_prefixes)[bucket_assignments_train == bucket]
                dt_train_bucket = dataset_manager.get_relevant_data_by_indexes(dt_train_prefixes, relevant_cases_bucket)
                train_y = dataset_manager.get_label(dt_train_bucket, label_col=label_col, mode=mode)

                feature_combiner = FeatureUnion([(method, EncoderFactory.get_encoder(method, **cls_encoder_args)) for method in methods])
                pipelines[bucket] = Pipeline([('encoder', feature_combiner), ('cls', ClassifierFactory.get_classifier(cls_method, **cls_args))])
                pipelines[bucket].fit(dt_train_bucket, train_y)

            pickle_file = os.path.join(home_dir, pickles_dir, '%s_%s_%s_%s_%s.pkl' % (dataset_ref, method_name, cls_method, label_col, n_min_cases_in_bucket))
            with open(pickle_file, 'wb') as f:
                pickle.dump(pipelines, f)
                pickle.dump(bucketer, f)

    # --- PREDICTION ---
    prefix_lengths_test = dt_test_prefixes.groupby(dataset_manager.case_id_col).size()

    for nr_events in range(min_prefix_length, max_prefix_length + 1):
        print("Predicting for %s events..." % nr_events)
        relevant_cases_nr_events = prefix_lengths_test[prefix_lengths_test == nr_events].index
        if len(relevant_cases_nr_events) == 0:
            break

        dt_test_nr_events = dataset_manager.get_relevant_data_by_indexes(dt_test_prefixes, relevant_cases_nr_events)
        result = pd.DataFrame()

        if dataset_ref == "BPI2012W" or dataset_ref == "BPI2012W_no_dup":
            current_prob_index = 5
        elif dataset_ref == "helpdesk":
            current_prob_index = 3
        else:
            current_prob_index = 1

        probs_to_add = range(1, current_prob_index) if current_prob_index > 1 else None

        for label_col in dataset_manager.label_cat_cols + dataset_manager.label_num_cols:
            mode = "class" if label_col in dataset_manager.label_cat_cols else "regr"
            
            pickle_file = os.path.join(home_dir, pickles_dir, '%s_%s_%s_%s_%s.pkl' % (dataset_ref, method_name, cls_method, label_col, n_min_cases_in_bucket))
            with open(pickle_file, 'rb') as f:
                pipelines = pickle.load(f)
                bucketer = pickle.load(f)

            bucket_assignments_test = bucketer.predict(dt_test_nr_events)
            preds = []
            case_ids = []

            for bucket in set(bucket_assignments_test):
                relevant_cases_bucket = dataset_manager.get_indexes(dt_test_nr_events)[bucket_assignments_test == bucket]
                dt_test_bucket = dataset_manager.get_relevant_data_by_indexes(dt_test_nr_events, relevant_cases_bucket)

                if len(relevant_cases_bucket) == 0:
                    continue
                elif bucket not in pipelines:
                    avg_target_value = [np.mean(target_df_[label_col])] if mode == "regr" else [dataset_manager.get_class_ratio(target_df_, label_col=label_col)]
                    preds_bucket = array(avg_target_value * len(relevant_cases_bucket))
                else:
                    preds_bucket = pipelines[bucket].predict_proba(dt_test_bucket)
                    if mode == "class" and pipelines[bucket]._final_estimator.hardcoded_prediction is not None:
                        tmp = np.zeros((len(preds_bucket), gateway_exits[label_col]))
                        tmp[:,preds_bucket[0]] = np.ones(len(preds_bucket))
                        preds_bucket = tmp
                
                if mode == "regr":
                    preds_bucket = preds_bucket.clip(min=0)
                elif preds_bucket.shape[1] != gateway_exits[label_col]:
                    if pipelines[bucket]._final_estimator.mean_prediction is not None:
                        classes_as_is = pipelines[bucket]._final_estimator.mean_prediction.index
                    else:
                        classes_as_is = pipelines[bucket]._final_estimator.cls.classes_
                    preds_bucket2 = np.zeros((len(preds_bucket), gateway_exits[label_col]))
                    ii = 0
                    for class_to_be in np.arange(gateway_exits[label_col]):
                        if class_to_be in classes_as_is:
                            preds_bucket2[:, class_to_be] = preds_bucket[:,ii]
                            ii+=1
                    preds_bucket = preds_bucket2

                preds.extend(preds_bucket)
                case_ids.extend(dataset_manager.get_indexes(dt_test_bucket))

            preds = np.array(preds)
            case_ids = [i.split('_')[0] for i in case_ids]

            if mode == "regr":
                predicted = pd.Series(preds, index=case_ids)
                result[label_col] = predicted
            elif mode == "class":
                for column in preds.T:
                    predicted = pd.Series(column, index=case_ids)
                    result["p%s" % current_prob_index] = predicted
                    current_prob_index += 1

        if probs_to_add is not None:
            for prob_to_add in probs_to_add:
                result["p%s" % prob_to_add] = 1

        formula_file = os.path.join(home_dir, formula_dir, '%s/test_len_%s.xes_formula.csv' % (dataset_ref, nr_events))
        testformula = pd.read_csv(formula_file, sep=";", header=None, usecols=[0,1], dtype=str)
        testformula.columns = [dataset_manager.case_id_col, 'formula']
        testformula[dataset_manager.case_id_col] = testformula[dataset_manager.case_id_col].astype(str).str.split("_").str[0]
        testformula.index = testformula[dataset_manager.case_id_col]

        result = pd.merge(result, testformula, left_index=True, right_index=True)

        result["predicted"] = -1
        terms = {}
        # NOTE: Removed 'timesincelastevent' from exclusions as it's not merged anymore
        exclude_cols = ['formula', 'predicted', 'timesincecasestart', 'remtime']
        
        for index, row in result.iterrows():
            for vn in result.columns:
                if vn not in exclude_cols:
                    terms[vn] = row[vn]
            
            # --- CORRECTED EVALUATION ---
            # Formula is Dynamic (Future only)
            # Prediction point is Event Completion (Elapsed time in next activity is 0)
            # Result: Remaining Time = Formula Result
            result.loc[index, "predicted"] = dataset_manager.evaluate_formula(row["formula"], terms)

        test_y = dataset_manager.get_label(dt_test_nr_events, label_col="remtime")
        test_y = pd.DataFrame({dataset_manager.case_id_col: test_y.index, 'remtime': test_y.values})
        test_y[dataset_manager.case_id_col] = test_y[dataset_manager.case_id_col].apply(lambda x: x.split("_")[0])
        result = pd.merge(result, test_y, on=dataset_manager.case_id_col)

        result.loc[result["predicted"] < 0, "predicted"] = 0

        current_results = pd.DataFrame(
            {"method": method_name, "cls": cls_method, "nr_events": nr_events, "predicted": result["predicted"],
             "actual": result["remtime"], "case_id": result[dataset_manager.case_id_col]})
        detailed_results = pd.concat([detailed_results, current_results], axis=0)

        if len(test_y) < 2:
            mae, rmse = 0, 0
        else:
            mae = mean_absolute_error(result["predicted"], result["remtime"])
            rmse = np.sqrt(mean_squared_error(result["predicted"], result["remtime"]))

        fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, cls_method, nr_events, "mae", mae, len(result["remtime"])))
        fout.write("%s,%s,%s,%s,%s,%s,%s\n" % (dataset_ref, method_name, cls_method, nr_events, "rmse", rmse, len(result["remtime"])))

    print("\n")

detailed_results.to_csv(detailed_results_file, sep=";", index=False)