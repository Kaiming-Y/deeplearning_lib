from typing import Dict, Any

import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.base import BaseEstimator


def grid_search_cv_simple(
    estimator: BaseEstimator,
    param_grid: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    scoring: str = "accuracy",
    cv: int = 5,
    n_jobs: int = -1,
    verbose: int = 0,
):
    """
    简单 GridSearch 封装。
    返回: best_estimator, best_params, best_score, search_obj
    """
    gs = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_, gs.best_score_, gs


def random_search_cv_simple(
    estimator: BaseEstimator,
    param_distributions: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    scoring: str = "accuracy",
    cv: int = 5,
    n_iter: int = 20,
    n_jobs: int = -1,
    random_state: int = 42,
    verbose: int = 0,
):
    """
    简单 RandomizedSearch 封装。
    返回: best_estimator, best_params, best_score, search_obj
    """
    rs = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        scoring=scoring,
        n_iter=n_iter,
        cv=cv,
        n_jobs=n_jobs,
        verbose=verbose,
        random_state=random_state,
    )
    rs.fit(X_train, y_train)
    return rs.best_estimator_, rs.best_params_, rs.best_score_, rs