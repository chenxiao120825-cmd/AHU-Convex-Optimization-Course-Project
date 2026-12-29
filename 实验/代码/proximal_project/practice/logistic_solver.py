import numpy as np
from scipy.special import expit
from lasso_solver import soft_threshold


def logistic_loss(A, b, x):
    margin = b * (A @ x)
    return np.mean(np.logaddexp(0, -margin))


def logistic_value(A, b, x, lam):
    loss = logistic_loss(A, b, x)
    penalty = lam * np.sum(np.abs(x))
    return loss + penalty


def logistic_gradient(A, b, x):
    margin = b * (A @ x)
    weight = -b * expit(-margin)
    return (A.T @ weight) / A.shape[0]


def solve_logistic_fixed(
    A, b, lam, step,
    tolerance=1e-6, max_iterations=10000
):
    x = np.zeros(A.shape[1])
    gradient = logistic_gradient(A, b, x)
    objective_history = []
    residual_history = []

    for k in range(max_iterations):
        x_new = soft_threshold(x - step * gradient, step * lam)

        # 在更新后的点计算残差，与目标值和返回解保持一致。
        new_gradient = logistic_gradient(A, b, x_new)
        check_point = soft_threshold(
            x_new - step * new_gradient,
            step * lam
        )
        stop_residual = np.linalg.norm(check_point - x_new) / step

        x = x_new
        gradient = new_gradient
        objective_history.append(logistic_value(A, b, x, lam))
        residual_history.append(stop_residual)

        if stop_residual < tolerance:
            break

    return x, objective_history, residual_history


def logistic_line_search(A, b, x, lam, initial_step):
    gradient = logistic_gradient(A, b, x)
    current_loss = logistic_loss(A, b, x)
    step = initial_step

    while True:
        x_new = soft_threshold(x - step * gradient, step * lam)
        delta_x = x_new - x
        upper_bound = (
            current_loss
            + gradient @ delta_x
            + np.sum(delta_x ** 2) / (2 * step)
        )
        if logistic_loss(A, b, x_new) <= upper_bound:
            return x_new, step
        step = step * 0.5


def solve_logistic_backtracking(
    A, b, lam, residual_step,
    tolerance=1e-6, max_iterations=10000
):
    x = np.zeros(A.shape[1])
    gradient = logistic_gradient(A, b, x)
    objective_history = []
    residual_history = []

    for k in range(max_iterations):
        x_new, chosen_step = logistic_line_search(
            A, b, x, lam, initial_step=1.0
        )

        # 在更新后的点计算残差，与目标值和返回解保持一致。
        new_gradient = logistic_gradient(A, b, x_new)
        check_point = soft_threshold(
            x_new - residual_step * new_gradient,
            residual_step * lam
        )
        stop_residual = np.linalg.norm(check_point - x_new) / residual_step

        x = x_new
        gradient = new_gradient
        objective_history.append(logistic_value(A, b, x, lam))
        residual_history.append(stop_residual)

        if stop_residual < tolerance:
            break

    return x, objective_history, residual_history


def solve_logistic_decay(
    A, b, lam, initial_step,
    tolerance=1e-6, max_iterations=10000
):
    x = np.zeros(A.shape[1])
    gradient = logistic_gradient(A, b, x)
    objective_history = []
    residual_history = []

    for k in range(max_iterations):
        current_step = initial_step / np.sqrt(k + 1)
        x_new = soft_threshold(
            x - current_step * gradient, current_step * lam
        )

        # 在更新后的点计算残差，与目标值和返回解保持一致。
        new_gradient = logistic_gradient(A, b, x_new)
        check_point = soft_threshold(
            x_new - initial_step * new_gradient,
            initial_step * lam
        )
        stop_residual = np.linalg.norm(check_point - x_new) / initial_step

        x = x_new
        gradient = new_gradient
        objective_history.append(logistic_value(A, b, x, lam))
        residual_history.append(stop_residual)

        if stop_residual < tolerance:
            break

    return x, objective_history, residual_history
