import numpy as np
import matplotlib.pyplot as plt


def plot_decision_boundary_2d(
    model,
    X,
    y,
    h: float = 0.02,
    show=True,
    ax=None,
):
    """
    在 2D 数据集上画分类器决策边界，只适合 2 维输入特征的 toy 问题。

    model: 有 .predict 或 .predict_proba 的 sklearn 模型 / 自己写的对象
    X: (N, 2)
    y: (N,)
    h: 网格步长
    """
    X = np.asarray(X)
    y = np.asarray(y)
    assert X.shape[1] == 2, "plot_decision_boundary_2d 仅支持二维特征"

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h),
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    # 优先用 predict_proba 第二列（正类概率），否则用 predict 结果
    if hasattr(model, "predict_proba"):
        Z = model.predict_proba(grid_points)
        if Z.ndim == 2 and Z.shape[1] > 1:
            Z = Z[:, 1]  # 取正类
        Z = Z.reshape(xx.shape)
    else:
        Z = model.predict(grid_points)
        Z = Z.reshape(xx.shape)

    if ax is None:
        fig, ax = plt.subplots()

    ax.contourf(xx, yy, Z, alpha=0.5)

    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k")

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Decision boundary (2D)")

    handles, _ = scatter.legend_elements()
    legend_labels = [f"class {i}" for i in np.unique(y)]
    ax.legend(handles, legend_labels, title="Classes")

    if show:
        plt.show()

    return ax