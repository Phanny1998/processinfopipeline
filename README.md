# The contingent value of process information in manufacturing lead time prediction

Code and results for Phan & Hoberg, *"The contingent value of process information in manufacturing lead time prediction"*. Python 3.11.

## Results

- `stability_figures_appendix/`: stability plots of the 70 logs (Section 4.2)
- `descriptives_per_log.xlsx`: descriptive statistics of each log (Table 4)
- `appendix_per_log.xlsx`: MAE and RER of each log (Section 5.1)
- `core/training_params/`: selected XGBoost hyperparameters of each log

The event logs are not included; rerun the simulation to regenerate them.

## Pipeline

1. `fifo251110.py`: simulate the 81 configurations (parameters in `myproject251110/config.py`)
2. `251210EDA.py`, `260107preprocessing.py`: stability check, keep stable logs
3. `260115step1_uniform_trimmer.py`: remove warm-up, sample 6,803 jobs per log
4. `260115metricscomputation.py`, `260115binninguniformlogs.py`: compute $H_{norm}$, $D_{path}$ and terciles
5. `260115preprocessinguniformlogs.py`, `generate_*.py`: prepare inputs for the predictors
6. `newbaseline_newlog0619_*.bat`: tune and run FA, SES and QT (`core/`)
7. `260126wapererun.py`: combine MAE and RER of all logs
8. `260121descriptivestatistics.py`, `260228analyze_results.ipynb`, `260805graphs.ipynb`, `appendix.ipynb`: tables, tests and figures

Scripts in `core/` and `260126wapererun.py` contain absolute paths (`F:\...`); change them to your local `out/251110/event_logs_processed_UNIFORM/`.

## Naming

- `RAG` in the code = RER in the paper; `FA2` = Flow Analysis
- Log names, e.g. `FIFO_EXP_l0.28_dedicated_C1_V1_A12_QC99_mild_all`: queue style (`hybrid30` = hybrid), number of stations (`A12`), QC pass rate (`QC99` = 0.99), heterogeneity

## Requirements

`pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `xgboost`, `scikit-posthocs`, `matplotlib`, `tqdm`, `openpyxl`
