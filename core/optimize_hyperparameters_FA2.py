'''import os
import pickle
from sys import argv

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline, FeatureUnion

import BucketFactory
import ClassifierFactory
import EncoderFactory
from DatasetManager import DatasetManager

train_file = argv[1]
bucket_encoding = "agg"
bucket_method = argv[2]
cls_encoding = argv[3]
cls_method = argv[4]
n_min_cases_in_bucket = int(argv[5])
n_iter = int(argv[6])

dataset_ref = os.path.splitext(train_file)[0]
# home_dirs = os.environ['PYTHONPATH'].split(":")
# home_dir = home_dirs[0]  # if there are multiple PYTHONPATHs, choose the first
# Windows-compatible path handling
# Windows-compatible path handling
if os.name == 'nt':  # Windows
    home_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:  # Linux/Mac
    home_dirs = os.environ['PYTHONPATH'].split(":")
    home_dir = home_dirs[0]
logs_dir = "logdata/"
results_dir = "results/CV/"
pickles_dir = "pkl/"
formula_dir = "formulas/"

encoding_dict = {
    "laststate": ["static", "last"],
    "agg": ["static", "agg"],
    "index": ["static", "index"],
    "combined": ["static", "last", "agg"]}

method_name = "%s_%s" % (bucket_method, cls_encoding)
methods = encoding_dict[cls_encoding]

outfile = os.path.join(home_dir, results_dir,
                       "CV_%s_%s_%s_%s_FA2.csv" % (dataset_ref, method_name, cls_method, n_min_cases_in_bucket))

random_state = 22
fillna = True
cls_params_names = ['n_estimators', 'learning_rate', 'subsample', 'max_depth', 'colsample_bytree', 'min_child_weight']

##### MAIN PART ######

with open(outfile, 'w') as fout:
    fout.write("%s;%s;%s;%s;%s;%s;%s\n" % ("label_col", "method", "cls", ";".join(cls_params_names), "nr_events", "metric", "score"))

    dataset_manager = DatasetManager(dataset_ref)
    dtypes = {col: "str" for col in dataset_manager.dynamic_cat_cols + dataset_manager.static_cat_cols +
              [dataset_manager.case_id_col, dataset_manager.timestamp_col]}
    for col in dataset_manager.dynamic_num_cols + dataset_manager.static_num_cols:
        dtypes[col] = "float"

    # if dataset_manager.mode == "regr":
    #     dtypes[dataset_manager.label_col] = "float"  # if regression, target value is float
    # else:
    #     dtypes[dataset_manager.label_col] = "str"  # if classification, preserve and do not interpret dtype of label

    data = pd.read_csv(os.path.join(home_dir, logs_dir, train_file), sep=";", dtype=dtypes)
    #data = data.head(30000)
    #data[dataset_manager.timestamp_col] = pd.to_datetime(data[dataset_manager.timestamp_col])
    # MuProMAC uses numeric timestamps (seconds since start), not datetime strings
    # Comment out the conversion for MuProMAC datasets
    if dataset_ref.startswith('FIFO_EXP') or dataset_ref.startswith('mupromac'):
        pass  # Keep numeric timestamps as-is
    else:
        data[dataset_manager.timestamp_col] = pd.to_datetime(data[dataset_manager.timestamp_col])
    # split data into training and validation sets
    train_, _ = dataset_manager.split_data(data, train_ratio=0.8)
    train_, test = dataset_manager.split_data(train_, train_ratio=0.83)  # validation set starts from 2/3 till 80% of the whole data

    # consider prefix lengths until 90th percentile of case length
    min_prefix_length = 2
    max_prefix_length = dataset_manager.max_prefix_length
    #max_prefix_length = min(6, dataset_manager.get_pos_case_length_quantile(data, 0.95))
    del data

    dt_test_prefixes = dataset_manager.generate_prefix_data(test, min_prefix_length, max_prefix_length)

    # file with activities and gateways to predict
    target_df_ = pd.read_csv(os.path.join(home_dir, logs_dir, "target/target_%s" % train_file),
                            dtype={'%s' % dataset_manager.case_id_col: str})

    gateway_exits = {}
    for gateway in dataset_manager.label_cat_cols:
        gateway_exits[gateway] = target_df_.loc[target_df_[gateway] != -1][gateway].nunique()

    # extract arguments
    # bucketer_args = {#'encoding_method': bucket_encoding,
    #                  'case_id_col': dataset_manager.case_id_col,
    #                  'cat_cols': [dataset_manager.activity_col],
    #                  'num_cols': [],
    #                  'random_state': random_state}

    cls_encoder_args = {'case_id_col': dataset_manager.case_id_col,
                        'static_cat_cols': dataset_manager.static_cat_cols,
                        'static_num_cols': dataset_manager.static_num_cols,
                        'dynamic_cat_cols': dataset_manager.dynamic_cat_cols,
                        'dynamic_num_cols': dataset_manager.dynamic_num_cols,
                        'fillna': fillna}

    for i in range(n_iter):
        n_estimators = np.random.randint(40, 1000)
        learning_rate = np.random.uniform(0.01, 0.07)
        subsample = np.random.uniform(0.5, 1)
        max_depth = np.random.randint(3, 9)
        colsample_bytree = np.random.uniform(0.4, 1)
        min_child_weight = np.random.randint(1, 3)

        params = {'n_estimators': n_estimators,
                  'learning_rate': learning_rate,
                  'subsample': subsample,
                  'max_depth': max_depth,
                  'colsample_bytree': colsample_bytree,
                  'min_child_weight': min_child_weight,
                  'min_cases_for_training': n_min_cases_in_bucket}

        print("Cls params are: %s" % str(list(params.values())))

        for label_col in dataset_manager.label_cat_cols + dataset_manager.label_num_cols:

            # determine prediction problem - regression or classification
            if label_col in dataset_manager.label_cat_cols:
                print("%s - categorical" % label_col)
                mode = "class"
                pos_label = "true"
            elif label_col in dataset_manager.label_num_cols:
                print("%s - numeric" % label_col)
                mode = "regr"

            params['mode'] = mode
            target_df = target_df_[[dataset_manager.case_id_col, label_col]]
            train = train_.groupby(dataset_manager.case_id_col, as_index=False).apply(dataset_manager.add_target, target_df, label_col)

            # discard cases where a given regression_activity or a gateway (decision point) did not occur, i.e. target undefined
            train = train[train[label_col] != -1]

            # create prefix logs
            dt_train_prefixes = dataset_manager.generate_prefix_data(train, min_prefix_length, max_prefix_length)
            #dt_test_prefixes = dataset_manager.generate_prefix_data(test, min_prefix_length, max_prefix_length)

            print(dt_train_prefixes.shape)
            print(dt_test_prefixes.shape)


            # Bucketing prefixes based on control flow
            print("Bucketing prefixes...")
            #bucketer = BucketFactory.get_bucketer(bucket_method, **bucketer_args)
            bucketer = BucketFactory.get_bucketer(bucket_method, case_id_col=dataset_manager.case_id_col)
            bucket_assignments_train = bucketer.fit_predict(dt_train_prefixes)

            pipelines = {}

            # train and fit pipeline for each bucket
            for bucket in set(bucket_assignments_train):
                print("Fitting pipeline for bucket %s..." % bucket)
                relevant_cases_bucket = dataset_manager.get_indexes(dt_train_prefixes)[bucket_assignments_train == bucket]
                dt_train_bucket = dataset_manager.get_relevant_data_by_indexes(dt_train_prefixes,
                                                                               relevant_cases_bucket)  # one row per event
                train_y = dataset_manager.get_label(dt_train_bucket, label_col=label_col, mode=mode)

                feature_combiner = FeatureUnion(
                    [(method, EncoderFactory.get_encoder(method, **cls_encoder_args)) for method in methods])
                pipelines[bucket] = Pipeline(
                    [('encoder', feature_combiner), ('cls', ClassifierFactory.get_classifier(cls_method, **params))])

                pipelines[bucket].fit(dt_train_bucket, train_y)

            pickle_file = os.path.join(home_dir, pickles_dir,
                                       '%s_%s_%s_%s_%s_%s.pkl' % (dataset_ref, method_name, cls_method, label_col, n_min_cases_in_bucket, i))
            with open(pickle_file, 'wb') as f:
                pickle.dump(pipelines, f)
                pickle.dump(bucketer, f)


        prefix_lengths_test = dt_test_prefixes.groupby(dataset_manager.case_id_col).size()

        pred_remtime = []
        true_remtime = []

        # test separately for each prefix length
        for nr_events in range(min_prefix_length, max_prefix_length + 1):
            print("Predicting for %s events..." % nr_events)

            # select only cases that are at least of length nr_events
            relevant_cases_nr_events = prefix_lengths_test[prefix_lengths_test == nr_events].index

            if len(relevant_cases_nr_events) == 0:
                break

            dt_test_nr_events = dataset_manager.get_relevant_data_by_indexes(dt_test_prefixes, relevant_cases_nr_events)
            del relevant_cases_nr_events
            result = pd.DataFrame()

            if dataset_ref == "BPI2012W" or dataset_ref == "BPI2012W_no_dup":
                current_prob_index = 5
            elif dataset_ref == "helpdesk":
                current_prob_index = 3
            else:
                current_prob_index = 1

            # add probabilities of dead and phantom branches
            probs_to_add = None
            if current_prob_index > 1:
                probs_to_add = range(1, current_prob_index)

            for label_col in dataset_manager.label_cat_cols + dataset_manager.label_num_cols:
                if label_col in dataset_manager.label_cat_cols:
                    print("Predicting %s" % label_col)
                    mode = "class"
                    pos_label = "true"
                elif label_col in dataset_manager.label_num_cols:
                    print("Predicting %s" % label_col)
                    mode = "regr"
                pickle_file = os.path.join(home_dir, pickles_dir,
                                           '%s_%s_%s_%s_%s_%s.pkl' % (dataset_ref, method_name, cls_method, label_col, n_min_cases_in_bucket, i))

                with open(pickle_file, 'rb') as f:
                    pipelines = pickle.load(f)
                    bucketer = pickle.load(f)


                # assign a bucket to each test case
                bucket_assignments_test = bucketer.predict(dt_test_nr_events)

                # use appropriate classifier for each bucket of test cases
                # for evaluation, collect predictions from different buckets together
                preds = []
                case_ids = []
                for bucket in set(bucket_assignments_test):
                    relevant_cases_bucket = dataset_manager.get_indexes(dt_test_nr_events)[bucket_assignments_test == bucket]
                    dt_test_bucket = dataset_manager.get_relevant_data_by_indexes(dt_test_nr_events,
                                                                                  relevant_cases_bucket)  # one row per event

                    if len(relevant_cases_bucket) == 0:
                        continue

                    elif bucket not in pipelines:
                        # regression - use mean value (in training set) as prediction
                        # classification - use the historical class ratio
                        print("Bucket is not in pipeline, defaulting to averages")
                        avg_target_value = [np.mean(target_df_[label_col])] if mode == "regr" else [
                            dataset_manager.get_class_ratio(target_df_, label_col=label_col)]
                        preds_bucket = avg_target_value * len(relevant_cases_bucket)

                    else:
                        # make actual predictions
                        preds_bucket = pipelines[bucket].predict_proba(dt_test_bucket)
                        if mode == "class" and pipelines[bucket]._final_estimator.hardcoded_prediction is not None:
                            tmp = np.zeros((len(preds_bucket), gateway_exits[label_col]))
                            tmp[:,preds_bucket[0]] = np.ones(len(preds_bucket))
                            preds_bucket = tmp
                        case_ids_bucket = dataset_manager.get_indexes(dt_test_bucket)

                    if mode == "regr":
                        # if cycle time is predicted to be negative, make it zero
                        preds_bucket = preds_bucket.clip(min=0)
                    elif preds_bucket.shape[1] != gateway_exits[label_col]:
                        # if some branches were not present in the training set, thus are never predicted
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
                    case_ids.extend(case_ids_bucket)

                preds = np.array(preds)  # convert list of arrays to 2D array
                case_ids = [i.split('_')[0] for i in case_ids]
                if mode == "regr":
                    predicted = pd.Series(preds)
                    predicted.index = case_ids
                    result[label_col] = predicted

                elif mode == "class":
                    for column in preds.T:
                        predicted = pd.Series(column)
                        predicted.index = case_ids
                        result["p%s"%current_prob_index] = predicted
                        current_prob_index += 1

            if probs_to_add is not None:
                for prob_to_add in probs_to_add:
                    result["p%s" % prob_to_add] = 1

            # read in the file with test cases and formulae
            formula_file = os.path.join(home_dir, formula_dir, '%s/test_len_%s.xes_formula.csv' % (dataset_ref, nr_events))
            testformula = pd.read_csv(formula_file, sep=";", header=None, usecols=[0,1], dtype=str)
            testformula.columns = [dataset_manager.case_id_col, 'formula']
            testformula.index = testformula[dataset_manager.case_id_col]

            result = pd.merge(result, testformula, left_index=True, right_index=True)
            result["predicted"] = -1

            terms = {}  # dictionary to store formula terms
            for index, row in result.iterrows():
                for vn in list(result.columns)[:-3]:
                    terms[vn] = row[vn]
                    #locals()[vn] = row[vn]
                result.loc[index, "predicted"] = dataset_manager.evaluate_formula(row["formula"], terms)


            # extract actual label values
            test_y = dataset_manager.get_label(dt_test_nr_events, label_col="remtime")  # one row per case
            test_y = pd.DataFrame({dataset_manager.case_id_col: test_y.index, 'remtime': test_y.values})
            test_y[dataset_manager.case_id_col] = test_y[dataset_manager.case_id_col].apply(lambda x: x.split("_")[0])
            result = pd.merge(result, test_y, on=dataset_manager.case_id_col)

            result.loc[result["predicted"]<0, "predicted"] = 0  # if remaining time is predicted to be negative, make it zero
            pred_remtime.extend(result["predicted"])
            true_remtime.extend(result["remtime"])

        mae = mean_absolute_error(pred_remtime, true_remtime)
        rmse = np.sqrt(mean_squared_error(pred_remtime, true_remtime))

        cls_params_str = ";".join([str(params[param]) for param in cls_params_names])

        fout.write("%s;%s;%s;%s;%s;%s;%s\n" % ("remtime2", method_name, cls_method, cls_params_str, nr_events, "mae", mae))
        fout.write("%s;%s;%s;%s;%s;%s;%s\n" % ("remtime2", method_name, cls_method, cls_params_str, nr_events, "rmse", rmse))'''

import os
#import pickle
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
bucket_encoding = "agg"
bucket_method = argv[2]
cls_encoding = argv[3]
cls_method = argv[4]
n_min_cases_in_bucket = int(argv[5])
n_iter = int(argv[6])

dataset_ref = os.path.splitext(train_file)[0]

if os.name == 'nt':  # Windows
    home_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:  # Linux/Mac
    home_dirs = os.environ['PYTHONPATH'].split(":")
    home_dir = home_dirs[0]

logs_dir = r"F:\Phan_KLU\simulrerun260619\out\251110\event_logs_processed_UNIFORM"
results_dir = "results/CV/"
#pickles_dir = "pkl579/"
formula_dir = "formulas/"

encoding_dict = {
    "laststate": ["static", "last"],
    "agg": ["static", "agg"],
    "index": ["static", "index"],
    "combined": ["static", "last", "agg"]}

method_name = "%s_%s" % (bucket_method, cls_encoding)
methods = encoding_dict[cls_encoding]

outfile = os.path.join(home_dir, results_dir,
                       "CV_%s_%s_%s_%s_FA2.csv" % (dataset_ref, method_name, cls_method, n_min_cases_in_bucket))

random_state = 22
fillna = True
cls_params_names = ['n_estimators', 'learning_rate', 'subsample', 'max_depth', 'colsample_bytree', 'min_child_weight']

##### MAIN PART ######

with open(outfile, 'w') as fout:
    fout.write("%s;%s;%s;%s;%s;%s;%s\n" % ("label_col", "method", "cls", ";".join(cls_params_names), "nr_events", "metric", "score"))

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

    # Split Data
    train_, _ = dataset_manager.split_data(data, train_ratio=0.8)
    train_, test = dataset_manager.split_data(train_, train_ratio=0.83) 

    min_prefix_length = 2
    max_prefix_length = dataset_manager.max_prefix_length
    del data

    dt_test_prefixes = dataset_manager.generate_prefix_data(test, min_prefix_length, max_prefix_length)

    # --- FIX 1: Robust Target Loading ---
    # We use pd.to_numeric to ensure we count gateway exits exactly the same way
    # as generate_fa_formulas_resource_level.py does.
    target_path = os.path.join(home_dir, logs_dir, "target/target_%s" % train_file)
    target_df_ = pd.read_csv(target_path, dtype={'%s' % dataset_manager.case_id_col: str})

    # gateway_exits = {}
    # for gateway in dataset_manager.label_cat_cols:
    #     # Force numeric conversion to match formula generator logic
    #     s = pd.to_numeric(target_df_[gateway], errors='coerce')
    #     gateway_exits[gateway] = s[s != -1].nunique()
    # Use the stable helper function
    log_path = os.path.join(home_dir, logs_dir, train_file)
    gateway_exits = get_stable_gateway_exits(log_path, dataset_manager.label_cat_cols)
    # ------------------------------------

    cls_encoder_args = {'case_id_col': dataset_manager.case_id_col,
                        'static_cat_cols': dataset_manager.static_cat_cols,
                        'static_num_cols': dataset_manager.static_num_cols,
                        'dynamic_cat_cols': dataset_manager.dynamic_cat_cols,
                        'dynamic_num_cols': dataset_manager.dynamic_num_cols,
                        'fillna': fillna}

    # --- OPTIMIZATION LOOP ---
    for i in range(n_iter):
        n_estimators = np.random.randint(40, 1000)
        learning_rate = np.random.uniform(0.01, 0.07)
        subsample = np.random.uniform(0.5, 1)
        max_depth = np.random.randint(3, 9)
        colsample_bytree = np.random.uniform(0.4, 1)
        min_child_weight = np.random.randint(1, 3)

        params = {'n_estimators': n_estimators,
                  'learning_rate': learning_rate,
                  'subsample': subsample,
                  'max_depth': max_depth,
                  'colsample_bytree': colsample_bytree,
                  'min_child_weight': min_child_weight,
                  'min_cases_for_training': n_min_cases_in_bucket,
                  'n_jobs': 4  # Limit each script to 4 CPU cores so they don't fight
                  # --- GPU PARAMETERS ---
                  #'tree_method': 'hist',  # Use 'hist' for modern XGBoost
                  #'device': 'cuda'        # Tells XGBoost to use the GPU
                  }

        print(f"Iter {i+1}/{n_iter} params: {list(params.values())}")
                # Store models for this iteration (in memory, not on disk)
        pipelines_by_label = {}
        bucketers_by_label = {}
        # Train models for ALL columns (Cat + Num)
        for label_col in dataset_manager.label_cat_cols + dataset_manager.label_num_cols:
            if label_col in dataset_manager.label_cat_cols:
                mode = "class"
            elif label_col in dataset_manager.label_num_cols:
                mode = "regr"

            params['mode'] = mode
            target_df = target_df_[[dataset_manager.case_id_col, label_col]]
            train = train_.groupby(dataset_manager.case_id_col, as_index=False).apply(dataset_manager.add_target, target_df, label_col)
            train = train[train[label_col] != -1]

            dt_train_prefixes = dataset_manager.generate_prefix_data(train, min_prefix_length, max_prefix_length)

            bucketer = BucketFactory.get_bucketer(bucket_method, case_id_col=dataset_manager.case_id_col)
            bucket_assignments_train = bucketer.fit_predict(dt_train_prefixes)

            pipelines = {}
            for bucket in set(bucket_assignments_train):
                relevant_cases_bucket = dataset_manager.get_indexes(dt_train_prefixes)[bucket_assignments_train == bucket]
                dt_train_bucket = dataset_manager.get_relevant_data_by_indexes(dt_train_prefixes, relevant_cases_bucket)
                train_y = dataset_manager.get_label(dt_train_bucket, label_col=label_col, mode=mode)

                feature_combiner = FeatureUnion([(method, EncoderFactory.get_encoder(method, **cls_encoder_args)) for method in methods])
                pipelines[bucket] = Pipeline([('encoder', feature_combiner), ('cls', ClassifierFactory.get_classifier(cls_method, **params))])
                pipelines[bucket].fit(dt_train_bucket, train_y)

            # Save models for this iteration (temporary)
            # pickle_file = os.path.join(home_dir, pickles_dir, '%s_%s_%s_%s_%s_%s.pkl' % (dataset_ref, method_name, cls_method, label_col, n_min_cases_in_bucket, i))
            # with open(pickle_file, 'wb') as f:
            #     pickle.dump(pipelines, f)
            #     pickle.dump(bucketer, f)
                            # Store in memory instead of saving to disk
            pipelines_by_label[label_col] = pipelines
            bucketers_by_label[label_col] = bucketer
        # --- EVALUATION ON VALIDATION SET ---
        prefix_lengths_test = dt_test_prefixes.groupby(dataset_manager.case_id_col).size()
        pred_remtime = []
        true_remtime = []

        for nr_events in range(min_prefix_length, max_prefix_length + 1):
            relevant_cases_nr_events = prefix_lengths_test[prefix_lengths_test == nr_events].index
            if len(relevant_cases_nr_events) == 0:
                break

            dt_test_nr_events = dataset_manager.get_relevant_data_by_indexes(dt_test_prefixes, relevant_cases_nr_events)
            result = pd.DataFrame()

            # Handle P-index offsets
            if dataset_ref == "BPI2012W" or dataset_ref == "BPI2012W_no_dup":
                current_prob_index = 5
            elif dataset_ref == "helpdesk":
                current_prob_index = 3
            else:
                current_prob_index = 1

            probs_to_add = range(1, current_prob_index) if current_prob_index > 1 else None

            # Generate Predictions
            for label_col in dataset_manager.label_cat_cols + dataset_manager.label_num_cols:
                mode = "class" if label_col in dataset_manager.label_cat_cols else "regr"
                
                # pickle_file = os.path.join(home_dir, pickles_dir, '%s_%s_%s_%s_%s_%s.pkl' % (dataset_ref, method_name, cls_method, label_col, n_min_cases_in_bucket, i))
                # with open(pickle_file, 'rb') as f:
                #     pipelines = pickle.load(f)
                #     bucketer = pickle.load(f)
                                # Retrieve models from memory (no disk I/O)
                pipelines = pipelines_by_label[label_col]
                bucketer = bucketers_by_label[label_col]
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

            # Merge Formulas
            formula_file = os.path.join(home_dir, formula_dir, '%s/test_len_%s.xes_formula.csv' % (dataset_ref, nr_events))
            testformula = pd.read_csv(formula_file, sep=";", header=None, usecols=[0,1], dtype=str)
            testformula.columns = [dataset_manager.case_id_col, 'formula']
            testformula[dataset_manager.case_id_col] = testformula[dataset_manager.case_id_col].astype(str).str.split("_").str[0]
            testformula.index = testformula[dataset_manager.case_id_col]

            result = pd.merge(result, testformula, left_index=True, right_index=True)
            result["predicted"] = -1

            terms = {}
            # --- FIX 2: True FA Logic (No Subtraction) ---
            # Exclude metadata columns
            #exclude_cols = ['formula', 'predicted', 'timesincecasestart', 'remtime'] 
            
            # for index, row in result.iterrows():
            #     for vn in result.columns:
            #         if vn not in exclude_cols:
            #             terms[vn] = row[vn]
                
            #     # Formula predicts Remaining Time directly (Future path only)
            #     result.loc[index, "predicted"] = dataset_manager.evaluate_formula(row["formula"], terms)
            exclude_cols = ['formula', 'predicted', 'timesincecasestart', 'remtime'] 
            for index, row in result.iterrows():
                for vn in result.columns:
                    if vn not in exclude_cols:
                        terms[vn] = row[vn]
                result.loc[index, "predicted"] = dataset_manager.evaluate_formula(row["formula"], terms)
            test_y = dataset_manager.get_label(dt_test_nr_events, label_col="remtime")
            test_y = pd.DataFrame({dataset_manager.case_id_col: test_y.index, 'remtime': test_y.values})
            test_y[dataset_manager.case_id_col] = test_y[dataset_manager.case_id_col].apply(lambda x: x.split("_")[0])
            result = pd.merge(result, test_y, on=dataset_manager.case_id_col)

            result.loc[result["predicted"] < 0, "predicted"] = 0
            pred_remtime.extend(result["predicted"])
            true_remtime.extend(result["remtime"])

        mae = mean_absolute_error(pred_remtime, true_remtime)
        rmse = np.sqrt(mean_squared_error(pred_remtime, true_remtime))

        cls_params_str = ";".join([str(params[param]) for param in cls_params_names])

        fout.write("%s;%s;%s;%s;%s;%s;%s\n" % ("remtime2", method_name, cls_method, cls_params_str, nr_events, "mae", mae))
        fout.write("%s;%s;%s;%s;%s;%s;%s\n" % ("remtime2", method_name, cls_method, cls_params_str, nr_events, "rmse", rmse))
                # Free memory before next iteration
        pipelines_by_label.clear()
        bucketers_by_label.clear()