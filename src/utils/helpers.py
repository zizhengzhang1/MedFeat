import json
import re

import numpy as np
import pandas as pd


def parse_python(text):
    # the python code is wrapped in ```python and ```
    code = text.replace("```python", "").replace("```", "")
    lines = code.split("\n")
    function_names = []
    for line in lines:
        # Only consider lines that start with 'def ' (not indented)
        if line.lstrip() == line and line.startswith("def "):
            # Extract function name before first '('
            fn_name = line[4:].split("(")[0].strip()
            function_names.append(fn_name)
    return function_names, code


def _dynamic_column_pattern(config):
    escaped = re.escape(config["dynamic_column_template"])
    pattern = escaped.replace(re.escape("{feature}"), "(.+)").replace(re.escape("{timepoint}"), r"\d+")
    return re.compile(f"^{pattern}$")


def get_long_feature_name(feature_name, config):
    """
    Get the long feature name from the wide feature name, e.g. 'heart_rate_t0' -> 'heart_rate'
    """
    match = _dynamic_column_pattern(config).match(feature_name)
    return match.group(1) if match else feature_name


def get_wide_feature_name(columns, feature_types, config):
    """
    Expand only dynamic features across timepoints; keep static features unchanged.
    e.g. ['heart_rate', 'sex'] -> ['heart_rate_t0', 'heart_rate_t1', 'heart_rate_t2', 'sex']
    """
    template = config["dynamic_column_template"]
    expanded_columns = []
    for column in columns:
        if feature_types.get(column) == "dynamic":
            expanded_columns.extend(
                template.format(feature=column, timepoint=timepoint)
                for timepoint in config["timepoints"]
            )
        else:
            expanded_columns.append(column)
    return expanded_columns


def get_feature_values(feature_list, feature_values, config):
    feature_value_dict = {}
    for k in feature_list:
        feature_name = get_long_feature_name(k, config)
        if feature_name in feature_values and feature_name not in feature_value_dict:
            feature_value_dict[feature_name] = feature_values[feature_name]
    return json.dumps(feature_value_dict, indent=2)


def aggregate_feature_importance(importance_df, config):
    """
    aggregate the importance_df to long format
    """
    importance_df_copy = importance_df.copy()
    importance_df_copy["long_name"] = importance_df_copy["feature"].apply(
        lambda f: get_long_feature_name(f, config)
    )

    importance_df_long = (
        importance_df_copy.groupby("long_name", as_index=False)
        .agg({"importance": "mean"})
        .rename(columns={"long_name": "feature"})
    )

    return importance_df_long.sort_values("importance", ascending=False).reset_index(drop=True)


def sanity_check(df):
    """
    Coerce all columns to numeric and replace non-finite values with NaN.
    """
    df = df.replace([np.inf, -np.inf], np.nan)
    numeric_cols = {col: pd.to_numeric(df[col], errors="coerce") for col in df.columns}
    return pd.DataFrame(numeric_cols, index=df.index)
