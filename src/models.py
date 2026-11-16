"""模型定义：常数基线、正则化 Logistic Regression、Random Forest、
HistGradientBoosting（梯度提升树，可扩展的第三算法）。

预处理口径（proposal 第 4 节）：
  - LR：数值列中位数插补 + 标准化；分类列常数插补 + one-hot（忽略未知类别）；
  - RF：数值列中位数插补；分类列常数插补 + one-hot；**不做标准化**；
  - HGB：原生支持数值 NaN 与 pandas category 列（categorical_features="from_dtype"），
    不需要插补/标准化预处理层；
  - 预处理仅在训练折上 fit（由 sklearn Pipeline 保证）；
  - 排除变量（client_id、原始 campaign_id、发送后状态字段）在 features.py
    阶段就不会进入特征矩阵。

调参：小规模等预算网格（每算法 3 个设置），以 3 个扩展折上 Sets A/B 平均
验证 AP 选择唯一设置，保证 RQ2 的特征对比受控。

时序选项：fit 支持 sample_weight（时间衰减权重，见 run_experiments 的
--decay-half-life），越近的样本权重越高，用于应对流行率随时间漂移。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   StandardScaler)

from src import config


class ConstantBaseline:
    """训练集流行率常数预测器（RQ1 的 probability baseline）。"""

    def __init__(self) -> None:
        self.prevalence_: float = np.nan

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ConstantBaseline":
        self.prevalence_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.prevalence_)


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """按 dtype 划分数值/分类列（category 与 object 均视为分类）。"""
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return num, cat


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    """分类列统一转为字符串（bool/int/NaN 混合会让 one-hot 报错；
    NaN 转 "nan" 后作为独立类别，与 __missing__ 插补语义一致）。"""
    return X.astype(str)


def _preprocessor(num_cols: list[str], cat_cols: list[str],
                  scale: bool) -> ColumnTransformer:
    num_steps: list[tuple] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("to_object", FunctionTransformer(
            _as_object, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ],
        remainder="drop",
    )


def make_lr_pipeline(num_cols: list[str], cat_cols: list[str], C: float = 1.0) -> Pipeline:
    """正则化 LR：插补 + 标准化 + one-hot（列类型由训练数据决定）。"""
    return Pipeline([
        ("prep", _preprocessor(num_cols, cat_cols, scale=True)),
        ("clf", LogisticRegression(C=C, penalty="l2", solver="lbfgs",
                                   max_iter=2000, random_state=config.RANDOM_SEED)),
    ])


def make_rf_pipeline(num_cols: list[str], cat_cols: list[str],
                     min_samples_leaf: int = 5) -> Pipeline:
    """RF：插补 + one-hot，不做标准化。"""
    return Pipeline([
        ("prep", _preprocessor(num_cols, cat_cols, scale=False)),
        ("clf", RandomForestClassifier(
            n_estimators=config.RF_N_ESTIMATORS,
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1, random_state=config.RANDOM_SEED)),
    ])


def make_hgb_pipeline(learning_rate: float = 0.1) -> Pipeline:
    """梯度提升树：原生处理数值 NaN 与 category 列，无需预处理层。"""
    return Pipeline([
        ("clf", HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=config.HGB_MAX_ITER,
            early_stopping=False,
            random_state=config.RANDOM_SEED)),
    ])


def build_model(algorithm: str, param: float,
                X_train: pd.DataFrame) -> Pipeline:
    """按算法名、超参与训练数据的列类型构建完整管道（预处理仅见训练数据）。"""
    num_cols, cat_cols = split_feature_types(X_train)
    if algorithm == "lr":
        return make_lr_pipeline(num_cols, cat_cols, C=param)
    if algorithm == "rf":
        return make_rf_pipeline(num_cols, cat_cols, min_samples_leaf=int(param))
    if algorithm == "hgb":
        return make_hgb_pipeline(learning_rate=param)
    raise ValueError(f"未知算法: {algorithm}")


PARAM_GRIDS: dict[str, list[float]] = {
    "lr": list(config.LR_C_GRID),
    "rf": list(config.RF_MIN_LEAF_GRID),
    "hgb": list(config.HGB_LR_GRID),
}
