import json
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from exp import Exp
from prompts import generate_prompt
from utils.respond import generate_response
from utils.helpers import (
    aggregate_feature_importance,
    get_feature_values,
    get_wide_feature_name,
    parse_python,
    sanity_check,
)
from utils.logger import log_debug, log_info


class MedFeat:
    def __init__(self, df, df_label, config, args):
        self.config = config
        self.args = args
        self.df = df
        self.df_label = df_label
        self.id_column = config["id_column"]
        self.original_columns = df.columns
        self._refresh_split_masks(self.df)

        
        self.feature_values = json.load(open(config["data_root"] + config["feature_values"], "r"))
        self.feature_types = json.load(open(config["data_root"] + config["feature_types_path"], "r"))

        self.baseline_val_auc = args.baseline_val_auc
        self.importance_df = args.baseline_importance_df
        self.successful_features = []
        self.failed_features = []


    def _refresh_split_masks(self, df):
        id_values = df[self.id_column]
        self.train_mask = id_values.isin(set(self.args.train_ids)).to_numpy()
        self.val_mask = id_values.isin(set(self.args.val_ids)).to_numpy()
        self.test_mask = id_values.isin(set(self.args.test_ids)).to_numpy()

    def _ordered_feature_df(self, df):
        other_cols = sorted([c for c in df.columns if c not in [self.id_column]])
        return df[[self.id_column] + other_cols]

    def _join_columns_by_id(self, left_df, right_df, columns, how):
        if not columns:
            return left_df.copy()

        left_indexed = left_df.set_index(self.id_column)
        right_indexed = right_df.set_index(self.id_column)
        joined = left_indexed.join(right_indexed[columns], how=how)
        return joined.reset_index().sort_values(by=[self.id_column]).reset_index(drop=True)

    def _generate_code(self, features, feature_importance):
        feature_values = get_feature_values(features, self.feature_values, self.config)

        system_prompt, user_prompt = generate_prompt(
            feature_list=features,
            task_name=self.args.task_name,
            model_name=self.args.model_name,
            data=self.args.data,
            feature_values=feature_values,
            df_shape=self.args.df_shape,
            feature_importance=feature_importance,
            successful_features=self.successful_features,   
            failed_features=self.failed_features
        )

        response = generate_response(system_prompt, user_prompt, llm=self.args.llm)
        return parse_python(response)

    def _execute_generated_code(self, df, function_names, code):
        access_scope = {}
        exec(f"import pandas as pd\nimport numpy as np\n{code}", access_scope, access_scope)

        generated_functions = [access_scope[func_name] for func_name in function_names]
        results = []
        for split_df in [df[self.train_mask], df[self.val_mask], df[self.test_mask]]:
            split_result = split_df.copy(deep=True)
            for generated_function in generated_functions:
                split_result = generated_function(split_result)
            results.append(split_result)

        result_df = pd.concat(results, ignore_index=False)
        return result_df.sort_values(by=[self.id_column]).reset_index(drop=True)

    def _merge_generated_features(self, df_rest, source_df, generated_df):
        new_features = [col for col in generated_df.columns if col not in source_df.columns]

        feature_types = self.feature_types.copy()
        feature_types.update({feature: "static" for feature in new_features})

        existing_columns = set(df_rest.columns) | set([self.id_column])
        cols_to_join = [col for col in generated_df.columns if col not in existing_columns]
        result_df = self._join_columns_by_id(df_rest, generated_df, cols_to_join, how="outer")
        result_df = self._ordered_feature_df(result_df)
        return result_df, feature_types


    def _add_importance_to_selected_islands(self, islands, islands_to_keep):
        for i in islands_to_keep:
            experiment = islands[i]["experiment"]
            importance_df = experiment.calculate_feature_importance(experiment.X_val)
            islands[i]["importance_df"] = importance_df

    def _evaluate_new_features(self, df):
        df = df.copy()
        feature_columns = [col for col in df.columns if col != self.id_column]
        df[feature_columns] = sanity_check(df[feature_columns])

        experiment = Exp(self.args, self.config)
        experiment.prepare_data(df, self.df_label)
        val_auc = experiment.trainer()
        return val_auc, experiment


    def _process_island(self, iteration_num, island_idx, features):
        """Process a single island: generate features via LLM, execute code, evaluate."""
        log_info(f"Iteration {iteration_num+1}, Island {island_idx+1} started")
        df, feature_types = self.engine(self.df, features)
        auc, experiment = self._evaluate_new_features(df)
        log_info(
            f"Iteration {iteration_num+1}, Island {island_idx+1} Validation AUC: {auc}, Baseline Validation AUC: {self.baseline_val_auc}"
        )
        return {"auc": auc, "experiment": experiment, "feature_types": feature_types, "df": df}
    
    def get_island(self):
        """Get islands: select features from the feature pool based on the importance and the island type."""
        islands = {}
        importance_df = aggregate_feature_importance(self.importance_df, self.config)

        for i in range(self.args.num_islands):
            island_type = np.random.choice(["feature_wise", "time_wise"])
            if island_type == "time_wise":
                feature_pool = [col for col in self.feature_types.keys() if self.feature_types[col] == "dynamic"]
                pool_importance = importance_df[importance_df["feature"].isin(feature_pool)]
            if island_type == "feature_wise":
                feature_pool = [col for col in self.feature_types.keys() if self.feature_types[col] == "static"]
                pool_importance = importance_df[importance_df["feature"].isin(feature_pool)]

            weights = pool_importance["importance"].values
            weights = weights / weights.sum()
            features_in_pool = pool_importance["feature"].values
            size_of_island = min(self.args.size_of_island, len(features_in_pool))
            long_columns = list(np.random.choice(features_in_pool, size=size_of_island, replace=False, p=weights))

            columns = get_wide_feature_name(long_columns, self.feature_types, self.config)

            islands[i] = {"features": columns, "island_type": island_type}
            log_info(f"Island {i+1}: {columns}, Island type: {island_type}")
            
        return islands

    def engine(self, df, features):
        """Generate new features via LLM, execute code, and merge with the original dataframe."""
        df_original = df.copy()
        df_rest = df.drop(columns=features)
        df = df.loc[:, features + [self.id_column]]

        feature_importance = self.importance_df.loc[
            self.importance_df["feature"].isin(features),
            ["feature", "importance", "ranking"],
        ].copy()

        max_retries = 3

        for attempt in range(1, max_retries + 1):
            try:
                function_names, code = self._generate_code(features, feature_importance)
                log_debug(f"\nAttempt {attempt}/{max_retries} - generated code:\n{code}\n")

                result_df = self._execute_generated_code(df, function_names, code)
                return self._merge_generated_features(df_rest, df, result_df)
            except Exception as e:
                log_info(
                    f"Execution has an error on attempt {attempt}/{max_retries}: {e}\n{traceback.format_exc()}"
                )

                if attempt == max_retries:
                    log_info("Maximum retry attempts reached. Falling back to original dataframe and feature types.")
                    return df_original, self.feature_types




    def island_management(self, islands, baseline_val_auc):
        """Manage islands: select the island with the highest AUC, add importance to the selected islands"""
        islands_to_keep = {}

        max_auc_idx = max(islands, key=lambda i: islands[i]["auc"])

        if islands[max_auc_idx]["auc"] <= baseline_val_auc - self.args.buffer:
            log_info(
                f"No island passes the threshold (max auc {islands[max_auc_idx]['auc']} <= baseline auc {baseline_val_auc} - buffer {self.args.buffer}). No islands will be kept."
            )
        else:
            islands_to_keep[max_auc_idx] = islands[max_auc_idx]
            log_info(f"Island {max_auc_idx+1} with the highest auc will be kept")

        self._add_importance_to_selected_islands(islands, islands_to_keep)

        islands_to_leave = [i for i in islands if i not in islands_to_keep]
        for i in islands_to_leave:
            col_added = [col for col in islands[i]["df"].columns if col not in self.df.columns]
            self.failed_features.extend(col_added)
            log_info(
                f"Island {i+1} rejected. Failed features this round: {col_added}; total failed features: {len(self.failed_features)}"
            )

        for i in islands_to_keep:
            cols_to_add = [col for col in islands_to_keep[i]["df"].columns if col not in self.df.columns]

            self.successful_features.extend(cols_to_add)
            log_info(
                f"Island {i+1} accepted. Successful features this round: {cols_to_add}; total successful features: {len(self.successful_features)}"
            )

            self.df = self._join_columns_by_id(self.df, islands_to_keep[i]["df"], cols_to_add, how="left")
            self.df = self._ordered_feature_df(self.df)
            self._refresh_split_masks(self.df)
            self.baseline_val_auc = islands_to_keep[i]["auc"]
            self.importance_df = islands_to_keep[i]["importance_df"]

            for k, v in islands_to_keep[i]["feature_types"].items():
                if k not in self.feature_types:
                    self.feature_types[k] = v

    def run(self):
        """Run the MedFeat algorithm: get islands, process islands, manage islands."""

        for iteration_num in range(self.args.num_iterations):
            log_info("========================================================")
            log_info(f"Iteration {iteration_num+1}/{self.args.num_iterations} started")

            islands = self.get_island()

            with ThreadPoolExecutor(max_workers=len(islands)) as executor:
                futures = {
                    executor.submit(
                        self._process_island, iteration_num, i, islands[i]["features"]
                    ): i
                    for i in islands
                }
                for future in as_completed(futures):
                    i = futures[future]
                    result = future.result()
                    islands[i].update(result)

            self.island_management(islands, self.baseline_val_auc)

            log_info("========================================================")
            log_info(f"Iteration {iteration_num+1}/{self.args.num_iterations} finished")

        new_columns = [col for col in self.df.columns if col not in self.original_columns]
        log_info(f"New columns added: {new_columns}")

        return self.df, new_columns
