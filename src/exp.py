import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from utils.logger import log_info

class Exp:
    def __init__(self, args, config):
        self.args = args
        self.task_name = args.task_name
        self.model_name = args.model_name
        self.train_ids = args.train_ids
        self.val_ids = args.val_ids
        self.test_ids = args.test_ids
        self.config = config
        self.id_column = config["id_column"]

        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.model = None
        self.best_threshold = None

    def prepare_data(self, df, df_label):

        X_train = df[df[self.id_column].isin(self.train_ids)].drop(columns=[self.id_column])
        X_val = df[df[self.id_column].isin(self.val_ids)].drop(columns=[self.id_column])
        X_test = df[df[self.id_column].isin(self.test_ids)].drop(columns=[self.id_column])
        y_train = df_label[df_label[self.id_column].isin(self.train_ids)][str(self.task_name)]
        y_val = df_label[df_label[self.id_column].isin(self.val_ids)][str(self.task_name)]
        y_test = df_label[df_label[self.id_column].isin(self.test_ids)][str(self.task_name)]

        self.X_train, self.y_train, self.X_val, self.y_val, self.X_test, self.y_test = X_train, y_train, X_val, y_val, X_test, y_test

    def trainer(self):

        X_train = self.X_train
        y_train = self.y_train
        X_val = self.X_val
        y_val = self.y_val

        if self.model_name == "xgb":
            log_info("Training XGBoost...")
            scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
            params = {
                "scale_pos_weight": scale_pos_weight,
                "objective": "binary:logistic",
                "random_state": self.args.random_state,
                "n_jobs": -1,
                "tree_method": "hist",
            }
            model = XGBClassifier(**params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            self.model = model
        else:
            raise ValueError(f"Training path for model '{self.model_name}' is not implemented.")

        val_pred_proba = model.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_pred_proba)

        _fpr, tpr, thresholds = roc_curve(y_val, val_pred_proba)
        j_scores = tpr - _fpr
        best_threshold = thresholds[np.argmax(j_scores)]
        self.best_threshold = best_threshold

        return val_auc

    def test(self):

        X_test = self.X_test
        y_test = self.y_test

        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = y_pred_proba >= self.best_threshold
        self.y_pred = y_pred
        self.y_pred_proba = y_pred_proba

        auc = round(roc_auc_score(y_test, y_pred_proba), 3)
        auprc = round(average_precision_score(y_test, y_pred_proba), 3)
        f1 = round(f1_score(y_test, y_pred), 3)

        return auc, auprc, f1

    def calculate_feature_importance(self, X):
        """
        Calculate feature importance using SHAP values.

        Args:
            X: Input features (X_train, X_val, or X_test)

        Returns:
            DataFrame with columns ['feature', 'importance'] sorted by importance descending
        """
        model = self.model
        if self.model_name == "xgb":
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)
        else:
            raise ValueError(f"SHAP path for model '{self.model_name}' is not implemented.")
        # Tree explainers may return per-class SHAP values; keep the positive class.
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif getattr(shap_values, "ndim", 2) == 3:
            shap_values = shap_values[:, :, 1]
        raw_importances = np.abs(shap_values).mean(axis=0)

        normalized_importances = raw_importances / raw_importances.sum()
        importance_df = (
            pd.DataFrame(
                {
                    "feature": X.columns,
                    "importance": normalized_importances,
                }
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        importance_df["ranking"] = range(1, len(importance_df) + 1)

        return importance_df

    def run(self, df, df_label):
        """
        Main method that orchestrates the entire pipeline
        """
        self.prepare_data(df, df_label)

        self.trainer()

        test_auc, test_auprc, test_f1 = self.test()

        return test_auc, test_auprc, test_f1
