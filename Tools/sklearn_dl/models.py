from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import LinearSVC, SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator


# ============ 分类模型 ============

def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    C: float = 1.0,
    penalty: str = "l2",
    max_iter: int = 1000,
    multi_class: str = "auto",
    solver: str = "lbfgs",
) -> LogisticRegression:
    """
    训练一个简单的逻辑回归分类器。
    """
    model = LogisticRegression(
        C=C,
        penalty=penalty,
        max_iter=max_iter,
        multi_class=multi_class,
        solver=solver,
    )
    model.fit(X_train, y_train)
    return model


def train_linear_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    C: float = 1.0,
) -> LinearSVC:
    """
    线性 SVM 分类器（LinearSVC）。
    """
    model = LinearSVC(C=C)
    model.fit(X_train, y_train)
    return model


def train_rbf_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    C: float = 1.0,
    gamma: str = "scale",
) -> SVC:
    """
    RBF 核 SVM 分类器。
    """
    model = SVC(
        C=C,
        kernel="rbf",
        gamma=gamma,
        probability=False,  # 若需要 predict_proba 再改 True
    )
    model.fit(X_train, y_train)
    return model


def train_knn_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_neighbors: int = 5,
    weights: str = "uniform",
) -> KNeighborsClassifier:
    """
    kNN 分类器。
    """
    model = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    random_state: int = 42,
) -> RandomForestClassifier:
    """
    最常见的 RF 分类 baseline。
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


# ============ 回归模型 ============

def train_linear_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> LinearRegression:
    """
    最普通的线性回归。
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_ridge_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1.0,
) -> Ridge:
    """
    Ridge 回归 (L2 正则)。
    """
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    return model


def train_lasso_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1.0,
) -> Lasso:
    """
    Lasso 回归 (L1 正则)。
    """
    model = Lasso(alpha=alpha)
    model.fit(X_train, y_train)
    return model


# ============ 通用预测 ============

def predict_proba_if_possible(model: BaseEstimator, X: np.ndarray):
    """
    如果模型有 predict_proba，就调用；否则返回 None。
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return None