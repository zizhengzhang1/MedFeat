# Prompt templates and metadata for LLM feature engineering. Example code blocks for LLM guidance.

_EXAMPLE_MAP_RANGE_ABNORMALITY = """```python
def add_map_range_abnormality_interaction(df):
    \"\"\"
    Feature Name:
    MAP Range × Abnormality Count Interaction

    Clinical Rationale:
    Hemodynamic instability (high variance in blood pressure) combined with multiple abnormal vital signs indicates severe physiological decompensation. Patients with both unstable MAP and concurrent organ dysfunction markers have dramatically elevated mortality risk.

    Model-Awareness (XGBoost):
    XGBoost excels at capturing non-linear interactions and thresholds. This feature:
    - Uses grouped features (MAP measurements as a group) → row-wise aggregation (range computation)
    - Combines distance-to-threshold features (abnormal vital count) with variability metrics
    - Creates non-linear decision boundaries: high instability only becomes critical when paired with abnormalities
    - Avoids simple scaling/thresholding—instead exposes interaction structure for trees to split on

    Step-by-Step Transformation:
    1. Identify all MAP measurement columns (map_*, bp_systolic_*, bp_diastolic_*).
    2. Compute MAP range: max(MAP columns) - min(MAP columns) per row.
    3. Identify abnormal measurements (outside clinical reference range, e.g., MAP < 65 or MAP > 110).
    4. Count number of abnormal vital sign columns per row (binary flags for HR, RR, O2 sat, temp abnormality).
    5. Compute interaction: MAP_range × abnormality_count
    6. Handle missing values: if <2 valid MAP measurements, set feature to NaN.

    Relevance to XGBoost Model:
    Tree-based models benefit from multiplicative interactions that capture "tipping points" in risk.
    Single high instability may be tolerable; single abnormality may be transient. Together, they signal imminent crisis.

    Missing Value Handling:
    Propagate NaN if insufficient MAP measurements; treat missing abnormality count as 0 (no abnormalities detected).
    \"\"\"
    map_cols = [c for c in df.columns if 'map' in c.lower() or 'bp_systolic' in c.lower() or 'bp_diastolic' in c.lower()]
    abnormality_cols = [c for c in df.columns if 'abnormal_' in c.lower()]

    # Compute MAP range (instability proxy)
    if len(map_cols) >= 2:
        map_range = df[map_cols].max(axis=1) - df[map_cols].min(axis=1)
    else:
        df["map_range_abnormality_interaction"] = pd.NA
        return df

    # Count abnormalities (binary indicators of organ dysfunction)
    if len(abnormality_cols) > 0:
        abnormality_count = df[abnormality_cols].sum(axis=1)
    else:
        abnormality_count = 0

    # Multiplicative interaction: interaction only emerges when both components are elevated
    df["map_range_abnormality_interaction"] = map_range * abnormality_count

    return df
```"""

data_descriptions = {
    "example": """
A simulated cohort of hospitalised patients. Each row is a patient, with time-invariant
characteristics and vital signs repeatedly measured at three consecutive timepoints.
""",
}

task_dict = {
    "deterioration": "predict whether the patient will clinically deteriorate",
}

MODEL_PROMPT_GUIDANCE = {
    "xgb": {
        "model_name": "XGBoost",
        "feature_yes": "row-wise grouping and aggregation, global summary statistics over multiple features, complex temporal trending, interactions between static features and temporal features, cross-feature temporal relationships, informative missingness, clinical score calculations, evidence-based ratios and normalization, abnormality count, distance-to-threshold features, categorical encoding",
        "feature_no": "simple thresholding, trivial interaction, naive scaling, simple temporal patterns for a single feature",
    }
}


def _format_importance_text(feature_importance, total_features: int) -> str:
    lines = [
        f"- {row.feature}, importance: {row.importance:.4f}, ranking {row.ranking} among {total_features} features"
        for row in feature_importance.itertuples(index=False)
    ]
    return "\n\nFeature importance (SHAP values):\n" + "\n".join(lines)


def generate_prompt(
    feature_list: list[str],
    task_name: str,
    model_name: str,
    data: str,
    feature_values,
    df_shape: tuple[int, int],
    feature_importance,
    successful_features,
    failed_features,
) -> tuple[str, str]:

    model_guidance = MODEL_PROMPT_GUIDANCE[model_name]
    model_display_name = model_guidance["model_name"]
    feature_yes = model_guidance["feature_yes"]
    feature_no = model_guidance["feature_no"]

    data_description = data_descriptions[data]

    data_description += f"The dataset contains {df_shape[0]} rows and {df_shape[1]} features."

    task_description = task_dict[task_name]

    system_prompt = f"""You are a clinician-epidemiologist and data scientist assisting a feature engineering task for medical data.

Your task is to design new numerical features that complements {model_display_name} and improves performance on the following classification task: {task_description}. In the dataset, each row is a patient and each column is a feature.

Core principles you MUST follow:
1. Produce features that are difficult to learn for {model_display_name} such as {feature_yes}.
2. Do not produce features that are easy to learn for {model_display_name} such as {feature_no}.
3. Use given SHAP-based feature importance to guide the feature engineering process. Prioritise features that are likely to improve performance.
4. Use evidence-based clinical reasoning to ground the feature.
5. Prioritise features similar to previous accepted features and avoid features similar to failed features.
6. Handle missing values sensibly when relevant to avoid errors in the code execution.

Output requirements:
- Your answer must be a Python function snippet wrapped in ```python ... ``` and nothing else.
- The function must accept a pandas DataFrame `df` and return the modified DataFrame.
- The function MUST include a docstring explaining the feature name, clinical / epidemiological rationale and reference, step-by-step transformation logic, why this feature is suitable for {model_display_name}.

Example:
{_EXAMPLE_MAP_RANGE_ABNORMALITY}
"""

    importance_text = _format_importance_text(feature_importance, df_shape[1])

    feature_values_section = (
        "" if feature_values is None else f"Feature values (the meaning of the values for the categorical features below):\n{feature_values}"
    )

    successful_features_section = (
        ""
        if len(successful_features) == 0
        else f"Previously successful features:\n{chr(10).join(successful_features)}"
    )
    failed_features_section = (
        "" if len(failed_features) == 0 else f"Previously failed features:\n{chr(10).join(failed_features)}"
    )

    user_prompt = f"""
Dataset description:
{data_description}

Available features (column names):
{chr(10).join(feature_list)}
{importance_text}

{feature_values_section}

{successful_features_section}

{failed_features_section}
"""
    return system_prompt, user_prompt
