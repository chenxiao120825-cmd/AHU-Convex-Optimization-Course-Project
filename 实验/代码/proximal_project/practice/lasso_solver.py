import numpy as np

def lasso_value(A, b, x, lam):
    residual = A @ x - b
    loss = 0.5 * np.sum(residual ** 2)
    penalty = lam * np.sum(np.abs(x))
    return loss + penalty

def lasso_gradient(A, b, x):
    residual = A @ x - b
    return A.T @ residual

def soft_threshold(v, tau):
    magnitude = np.abs(v)
    reduced = np.maximum(magnitude - tau, 0)
    return np.sign(v) * reduced

def solve_lasso_fixed(
    A, b, lam, step,
    tolerance=1e-6, max_iterations=10000
):
    x = np.zeros(A.shape[1])
    gradient = lasso_gradient(A, b, x)
    objective_history = []
    residual_history = []

    for k in range(max_iterations):
        x_new = soft_threshold(x - step * gradient, step * lam)

        # 在更新后的点计算残差，与目标值和返回解保持一致。
        new_gradient = lasso_gradient(A, b, x_new)
        check_point = soft_threshold(
            x_new - step * new_gradient,
            step * lam
        )
        stop_residual = np.linalg.norm(check_point - x_new) / step

        x = x_new
        gradient = new_gradient
        objective_history.append(lasso_value(A, b, x, lam))
        residual_history.append(stop_residual)

        if stop_residual < tolerance:
            break

    return x, objective_history, residual_history




def lasso_loss(A, b, x):
    residual = A @ x - b
    return 0.5 * np.sum(residual ** 2)

def lasso_line_search(A, b, x, lam, initial_step):
    gradient = lasso_gradient(A, b, x)
    current_loss = lasso_loss(A, b, x)
    step = initial_step
    while True:
        v = x - step * gradient
        x_new = soft_threshold(v, step * lam)

        delta_x = x_new - x

        upper_bound = (
            current_loss
            + gradient @ delta_x
            + np.sum(delta_x ** 2) / (2 * step)
        )

        if lasso_loss(A, b, x_new) <= upper_bound:
            return x_new, step
        step = step * 0.5
        
        
def solve_lasso_backtracking(
    A, b, lam, residual_step,
    tolerance=1e-6, max_iterations=10000
):
    x = np.zeros(A.shape[1])
    gradient = lasso_gradient(A, b, x)
    objective_history = []
    residual_history = []

    for k in range(max_iterations):
        x_new, chosen_step = lasso_line_search(
            A, b, x, lam, initial_step=1.0
        )

        # 在更新后的点计算残差，与目标值和返回解保持一致。
        new_gradient = lasso_gradient(A, b, x_new)
        check_point = soft_threshold(
            x_new - residual_step * new_gradient,
            residual_step * lam
        )
        stop_residual = np.linalg.norm(check_point - x_new) / residual_step

        x = x_new
        gradient = new_gradient
        objective_history.append(lasso_value(A, b, x, lam))
        residual_history.append(stop_residual)

        if stop_residual < tolerance:
            break

    return x, objective_history, residual_history

def solve_lasso_decay(
    A, b, lam, initial_step,
    tolerance=1e-6, max_iterations=10000
):
    x = np.zeros(A.shape[1])
    gradient = lasso_gradient(A, b, x)
    objective_history = []
    residual_history = []

    for k in range(max_iterations):
        current_step = initial_step / np.sqrt(k + 1)
        x_new = soft_threshold(
            x - current_step * gradient, current_step * lam
        )

        # 在更新后的点计算残差，与目标值和返回解保持一致。
        new_gradient = lasso_gradient(A, b, x_new)
        check_point = soft_threshold(
            x_new - initial_step * new_gradient,
            initial_step * lam
        )
        stop_residual = np.linalg.norm(check_point - x_new) / initial_step

        x = x_new
        gradient = new_gradient
        objective_history.append(lasso_value(A, b, x, lam))
        residual_history.append(stop_residual)

        if stop_residual < tolerance:
            break

    return x, objective_history, residual_history
