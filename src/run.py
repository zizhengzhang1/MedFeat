import argparse
import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedShuffleSplit

from exp import Exp
from medfeat import MedFeat
from utils.logger import log_info, set_log_file

SEPARATOR = "=" * 80


@dataclass
class BaselineResult:
    val_auc: float
    test_auc: float
    test_auprc: float
    test_f1: float
    importance_df: pd.DataFrame


def suppress_warnings():
    warnings.filterwarnings("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", type=str, default="gpt-4o-2024-11-20")
    parser.add_argument("--data", type=str, default="example")
    parser.add_argument("--task_name", type=str, default="deterioration")
    parser.add_argument("--model_name", type=str, default="xgb")
    parser.add_argument("--num_iterations", type=int, default=1)
    parser.add_argument("--num_islands", type=int, default=1)
    parser.add_argument("--size_of_island", type=int, default=5)
    parser.add_argument("--buffer", type=float, default=0.01)
    parser.add_argument("--random_state", type=int, default=42)
    return parser.parse_args()


def create_run_dir(args) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path("log") / (
        f"{args.data}_{args.task_name}_{args.model_name}_{args.llm}_{args.random_state}_{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    set_log_file(str(run_dir / "run.log"))
    return run_dir


def load_config(data_name: str) -> dict:
    config_path = Path("src") / "conf" / f"{data_name}.yaml"
    with config_path.open("r") as file:
        return yaml.safe_load(file)


def load_wide_data(config: dict) -> pd.DataFrame:
    data_path = Path(config["data_root"]) / config["data_wide_root"]
    return pd.read_csv(data_path)


def preprocess_data(df, task_name, id_column, label_columns, random_state):
    if task_name not in df.columns:
        raise ValueError(f"Task column '{task_name}' is missing from input data.")

    df_shape = df.shape

    train_splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=random_state)
    train_idx, temp_idx = next(train_splitter.split(df, df[task_name]))
    train_rows = df.iloc[train_idx]
    temp_rows = df.iloc[temp_idx]

    val_test_splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=random_state)
    val_idx, test_idx = next(val_test_splitter.split(temp_rows, temp_rows[task_name]))
    val_rows = temp_rows.iloc[val_idx]
    test_rows = temp_rows.iloc[test_idx]

    train_ids = list(train_rows[id_column].unique())
    val_ids = list(val_rows[id_column].unique())
    test_ids = list(test_rows[id_column].unique())

    df_label = df[[id_column, task_name]].sort_values(by=id_column)
    df_features = df.drop(columns=label_columns).sort_values(by=[id_column])

    return df_features, df_label, df_shape, train_ids, val_ids, test_ids


def update_args_with_split_info(args, df_shape, train_ids, val_ids, test_ids):
    args.df_shape = df_shape
    args.train_ids = train_ids
    args.val_ids = val_ids
    args.test_ids = test_ids


def run_baseline(args, config, df, df_label) -> BaselineResult:
    exp = Exp(args, config)
    exp.prepare_data(df, df_label)
    val_auc = exp.trainer()
    test_auc, test_auprc, test_f1 = exp.test()
    importance_df = exp.calculate_feature_importance(exp.X_val)
    return BaselineResult(val_auc, test_auc, test_auprc, test_f1, importance_df)


def update_args_with_baseline(args, baseline: BaselineResult):
    args.baseline_test_auc = baseline.test_auc
    args.baseline_test_auprc = baseline.test_auprc
    args.baseline_test_f1 = baseline.test_f1
    args.baseline_val_auc = baseline.val_auc
    args.baseline_importance_df = baseline.importance_df


def run_medfeat(df, df_label, config, args):
    time_start = time.time()
    log_info("Running MedFeat")
    medfeat = MedFeat(df, df_label, config, args)
    transformed_df, new_columns = medfeat.run()
    time_used = round(time.time() - time_start, 3)
    return transformed_df, new_columns, time_used


def run_final_experiment(df, df_label, config, args):
    experiment = Exp(args, config)
    final_test_auc, final_test_auprc, final_test_f1 = experiment.run(df, df_label)
    metrics = {
        "auc": final_test_auc,
        "auprc": final_test_auprc,
        "f1": final_test_f1,
    }
    return experiment, metrics


def log_final_results(args, metrics, new_columns_count, time_used):
    log_info("========================================================")
    log_info("Results")
    log_info(
        f"Data: {args.data}, Task: {args.task_name}, Model Name: {args.model_name}, LLM: {args.llm}, "
        f"Num Iterations: {args.num_iterations}, Num Islands: {args.num_islands}, "
        f"Size of Island: {args.size_of_island}, Random State: {args.random_state}"
    )
    log_info(f"LLM AUC: {metrics['auc']}, Baseline AUC: {args.baseline_test_auc}")
    log_info(f"LLM AUPRC: {metrics['auprc']}, Baseline AUPRC: {args.baseline_test_auprc}")
    log_info(f"LLM F1: {metrics['f1']}, Baseline F1: {args.baseline_test_f1}")
    log_info(f"Number of new features: {new_columns_count}")
    log_info(f"Time Used: {time_used} seconds")


def build_results(args, metrics, new_columns_count, time_used):
    return {
        "data": args.data,
        "task_name": args.task_name,
        "model_name": args.model_name,
        "llm": args.llm,
        "num_iterations": args.num_iterations,
        "num_islands": args.num_islands,
        "size_of_island": args.size_of_island,
        "random_state": args.random_state,
        "llm_auc": metrics["auc"],
        "baseline_auc": args.baseline_test_auc,
        "improvement_auc": metrics["auc"] - args.baseline_test_auc,
        "llm_f1": metrics["f1"],
        "baseline_f1": args.baseline_test_f1,
        "improvement_f1": metrics["f1"] - args.baseline_test_f1,
        "llm_auprc": metrics["auprc"],
        "baseline_auprc": args.baseline_test_auprc,
        "improvement_auprc": metrics["auprc"] - args.baseline_test_auprc,
        "number_of_new_features": new_columns_count,
        "time_used": time_used,
    }


def save_outputs(run_dir: Path, results, experiment):
    with (run_dir / "results.json").open("w") as file:
        json.dump(results, file, indent=2)

    y_test = experiment.y_test.values if hasattr(experiment.y_test, "values") else experiment.y_test
    np.savez(
        run_dir / "predictions.npz",
        y_pred=experiment.y_pred,
        y_test=y_test,
        y_pred_proba=experiment.y_pred_proba,
    )
    log_info(f"Run outputs saved to {run_dir}/")


def main():
    suppress_warnings()
    args = parse_args()
    run_dir = create_run_dir(args)

    config = load_config(args.data)
    df = load_wide_data(config)
    df, df_label, df_shape, train_ids, val_ids, test_ids = preprocess_data(
        df=df,
        task_name=args.task_name,
        id_column=config["id_column"],
        label_columns=config["label_column"],
        random_state=args.random_state,
    )
    update_args_with_split_info(args, df_shape, train_ids, val_ids, test_ids)

    log_info(SEPARATOR)
    log_info(f"Data: {args.data}, Task name: {args.task_name}")
    log_info(SEPARATOR)
    log_info("Running Baseline")
    baseline = run_baseline(args, config, df, df_label)
    update_args_with_baseline(args, baseline)
    log_info("========================================================")

    df, new_columns, time_used = run_medfeat(df, df_label, config, args)
    experiment, metrics = run_final_experiment(df, df_label, config, args)

    log_final_results(args, metrics, len(new_columns), time_used)
    results = build_results(args, metrics, len(new_columns), time_used)
    save_outputs(run_dir, results, experiment)


if __name__ == "__main__":
    main()