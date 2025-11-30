# src/models.py
# -*- coding: utf-8 -*-
"""
Các hàm mô hình + metric cho Notebook 03 (Modeling)
- Chia train/test bằng NumPy
- Linear Regression (normal equation + gradient descent)
- Baseline đơn giản (mean predictor)
- Các metric: MAE, MSE, RMSE, R2
"""

from typing import Tuple, List

import numpy as np



# 1. TRAIN / TEST SPLIT



def train_test_split_np(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Chia train/test đơn giản bằng NumPy (không dùng sklearn).
    - X: (n_samples, n_features)
    - y: (n_samples,) hoặc (n_samples, 1)
    - test_size: tỉ lệ mẫu dành cho test (0 < test_size < 1)

    Trả về:
        X_train, X_test, y_train, y_test
    """
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    n_samples = X.shape[0]
    if y.shape[0] != n_samples:
        raise ValueError("X và y phải có cùng số dòng.")

    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size phải nằm trong (0, 1).")

    rng = np.random.default_rng(seed=random_state)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    n_test = int(n_samples * test_size)
    # đảm bảo 1 <= n_test <= n_samples-1
    n_test = max(1, min(n_samples - 1, n_test))

    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    return X_train, X_test, y_train, y_test




# 2. HỖ TRỢ LINEAR REGRESSION




def add_bias_column(X: np.ndarray) -> np.ndarray:
    """
    Thêm cột bias = 1 vào đầu ma trận X.
    Input:
        X: (n_samples, n_features)
    Output:
        X_with_bias: (n_samples, n_features + 1)
    """
    X = np.asarray(X, dtype=float)
    n_samples = X.shape[0]
    bias = np.ones((n_samples, 1), dtype=float)
    return np.hstack([bias, X])


def linear_regression_normal_eq(
    X: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 0.0,
) -> np.ndarray:
    """
    Huấn luyện Linear Regression bằng Normal Equation:
        w = (X^T X + λI)^(-1) X^T y

    - X: (n_samples, n_features) (đÃ CÓ bias nếu cần)
    - y: (n_samples,) hoặc (n_samples, 1)
    - l2_reg: hệ số regularization (λ). Nếu 0 -> không regularize.

    Trả về:
        w: (n_features,) – vector trọng số
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)

    n_samples, n_features = X.shape

    XtX = X.T @ X
    Xty = X.T @ y

    if l2_reg > 0.0:
        # Regularization: không regularize bias (giả sử tại vị trí 0)
        I = np.eye(n_features, dtype=float)
        I[0, 0] = 0.0
        XtX = XtX + l2_reg * I

    # Dùng solve thay vì inv cho ổn định số học
    w = np.linalg.solve(XtX, Xty)
    return w.ravel()


def linear_regression_predict(
    X: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """
    Dự đoán với Linear Regression:
        y_pred = X @ w

    - X: (n_samples, n_features) – PHẢI tương thích với w
    - w: (n_features,)

    Trả về:
        y_pred: (n_samples,)
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float).reshape(-1, 1)

    y_pred = X @ w
    return y_pred.ravel()


def linear_regression_gd(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 1e-3,
    n_epochs: int = 1000,
    l2_reg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Huấn luyện Linear Regression bằng Gradient Descent (full-batch).

    - X: (n_samples, n_features) (đÃ CÓ bias nếu cần)
    - y: (n_samples,) hoặc (n_samples, 1)
    - lr: learning rate
    - n_epochs: số vòng lặp
    - l2_reg: hệ số L2 regularization (0 nếu không dùng)

    Trả về:
        w: (n_features,)
        loss_history: (n_epochs,) – MSE mỗi epoch
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)

    n_samples, n_features = X.shape

    # Khởi tạo trọng số w = 0
    w = np.zeros((n_features, 1), dtype=float)
    loss_history: List[float] = []

    for epoch in range(n_epochs):
        # forward
        y_pred = X @ w
        error = y_pred - y

        mse = float(np.mean(error ** 2))
        loss_history.append(mse)

        # gradient của MSE: (2/n) * X^T (Xw - y)
        grad = (2.0 / n_samples) * (X.T @ error)

        # L2 regularization (không regularize bias)
        if l2_reg > 0.0:
            reg_mat = np.eye(n_features, dtype=float)
            reg_mat[0, 0] = 0.0
            grad += 2.0 * l2_reg * (reg_mat @ w)

        # update
        w -= lr * grad

    return w.ravel(), np.array(loss_history, dtype=float)




# 3. BASELINE MODEL



def mean_baseline_predict(
    y_train: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """
    Baseline đơn giản:
        Luôn dự đoán bằng mean(y_train) cho mọi mẫu.

    - y_train: (n_train,)
    - n_samples: số mẫu cần dự đoán (thường bằng len(y_test))

    Trả về:
        y_pred: (n_samples,) – toàn giá trị mean(y_train)
    """
    y_train = np.asarray(y_train, dtype=float).ravel()
    if y_train.size == 0:
        raise ValueError("y_train rỗng, không thể tạo baseline.")

    mean_val = float(np.mean(y_train))
    return np.full(shape=(n_samples,), fill_value=mean_val, dtype=float)


# 4. METRICS ĐÁNH GIÁ




def _check_y_shapes(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape y_true {y_true.shape} và y_pred {y_pred.shape} không khớp.")
    return y_true, y_pred


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    MAE = mean(|y_true - y_pred|)
    """
    y_true, y_pred = _check_y_shapes(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    MSE = mean((y_true - y_pred)^2)
    """
    y_true, y_pred = _check_y_shapes(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    RMSE = sqrt(MSE)
    """
    mse = mean_squared_error(y_true, y_pred)
    return float(np.sqrt(mse))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Hệ số xác định R^2:
        R^2 = 1 - SS_res / SS_tot
    """
    y_true, y_pred = _check_y_shapes(y_true, y_pred)

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))

    if ss_tot == 0.0:
        # y_true hằng số -> R^2 không xác định
        return float("nan")

    return 1.0 - ss_res / ss_tot
