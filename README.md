# MedFeat: Model-Aware and Explainability-Driven Feature Engineering with LLMs for Tabular Prediction

This is the official implementation of the paper: [MedFeat: Model-Aware and Explainability-Driven Feature Engineering with LLMs for Tabular Prediction](https://arxiv.org/abs/2603.02221)

![MedFeat workflow](figures/figure1.png)

## What is MedFeat

MedFeat is an autonomous feature engineering framework for tabular data of mixed feature types. It is designed to mimic how practitioners explore new predictive signals based on:

- a small, focused feature space,
- explainability signals (SHAP),
- inductive bias of the downstream learner,
- memory of successful and failed proposals



## Setup

```bash
conda env create -f environment.yml
conda activate medfeat
```

Set API credentials in your shell or a project-root `.env` file:

```bash
export OPENAI_API_KEY="your_key"
# optional if using a compatible endpoint
export BASE_URL="https://your-endpoint"
```



## Run MedFeat

From project root:

```bash
python src/run.py \
  --data example \
  --task_name deterioration \
  --model_name xgb \
  --num_iterations 3 \
  --num_islands 2 \
  --size_of_island 3 \
  --random_state 42 \
  --llm gpt-4o-2024-11-20
```

Equivalently,

```bash
bash src/run.sh
```

Outputs are saved to a timestamped directory in `log/`, including:

- `run.log`
- `results.json`
- `predictions.npz`



## Use Your Own Data

The repository currently contains one simulated dataset in `/data/example` .

1. Create a wide-format CSV with:
  - one row per patient,
  - one ID column,
  - one or more label columns,
  - static features as single columns,
  - temporal features named with a consistent template (example: `{feature}_t{timepoint}`).
2. Create `feature_types.json`:
  - map each base feature to `static` or `dynamic`.
3. Create `feature_values.json`:
  - optional but recommended mapping for categorical value meanings.
4. Add `src/conf/<your_data>.yaml` (copy `src/conf/example.yaml`) with:
  - `data_root`
  - `data_wide_root`
  - `feature_values`
  - `feature_types_path`
  - `id_column`
  - `dynamic_column_template`
  - `timepoints`
  - `label_column`
5. Update `data_descriptions` and `task_dict` in `src/prompts.py` for your dataset/task text used in prompting.
6. Run:

```bash
python src/run.py --data <your_data> --task_name <your_label> --model_name xgb
```

## Citation

If you use this repository, please cite:

```bibtex
@article{zhang2026medfeat,
  title   = {MedFeat: Model-Aware and Explainability-Driven Feature Engineering with LLMs for Clinical Tabular Prediction},
  author  = {Zhang, Zizheng and Li, Yiming and Xu, Justin and Wang, Jinyu and Wang, Rui and Song, Lei and Bian, Jiang and Eyre, David W and Fu, Jingjing},
  journal = {arXiv preprint arXiv:2603.02221},
  year    = {2026},
  doi     = {10.48550/arXiv.2603.02221}
}
```

