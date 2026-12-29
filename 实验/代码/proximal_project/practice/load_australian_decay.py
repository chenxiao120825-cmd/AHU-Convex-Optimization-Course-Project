import os
from project_paths import EXPERIMENT_DIR, configure_mosek_license

configure_mosek_license()

import numpy as np
from sklearn.datasets import load_svmlight_file
data_path = EXPERIMENT_DIR / "数据集" / "australian" / "australian_scale"
from lasso_solver import solve_lasso_decay, lasso_value
import cvxpy as cp
import time
import csv
import matplotlib.pyplot as plt
from pathlib import Path


experiment_dir = Path(__file__).resolve().parents[3]
figure_dir = experiment_dir / "图表" / "LASSO" / "australian"
result_dir = experiment_dir / "结果" / "LASSO" / "australian"
figure_dir.mkdir(parents=True, exist_ok=True)
result_dir.mkdir(parents=True, exist_ok=True)



A, b = load_svmlight_file(str(data_path))
print("数据矩阵形状：", A.shape)
print("标签形状：", b.shape)
print("前五个标签：", b[:5])
print("标签及数量：", np.unique(b, return_counts=True))


L_upper = float(A.multiply(A).sum())
step = 1.0 / L_upper
print("L 的上界：", L_upper)
print("残差评估步长：", step)


lambda_max = np.max(np.abs(A.T @ b))
lam = 0.01 * lambda_max
print("lambda_max:", lambda_max)
print("lambda:", lam)


tolerance = 1e-6
max_iterations = 10000
cpu_start = time.process_time()
wall_start = time.perf_counter()
x, objective_history, residuals = solve_lasso_decay(
    A, b, lam, step,
    tolerance=tolerance,
    max_iterations=max_iterations
)
wall_seconds = time.perf_counter() - wall_start
cpu_seconds = time.process_time() - cpu_start
print("CPU 时间（秒）：", cpu_seconds)
print("实际耗时（秒）：", wall_seconds)
print("实际迭代次数：", len(objective_history))
print("最终目标值：", lasso_value(A, b, x, lam))
print("最后记录的残差：", residuals[-1])
print("是否达到容差：", residuals[-1] < tolerance)
if residuals[-1] < tolerance:
    print("停止原因：达到残差容差")
else:
    print("停止原因：达到迭代次数上限")


x_ref = cp.Variable(A.shape[1])
problem = cp.Problem(
    cp.Minimize(
        0.5 * cp.sum_squares(A @ x_ref - b)
        + lam * cp.norm1(x_ref)
    )
)
problem.solve(solver=cp.MOSEK)
print("MOSEK 状态：", problem.status)


if problem.status == cp.OPTIMAL:
    our_value = lasso_value(A, b, x, lam)
    reference_value = lasso_value(A, b, x_ref.value, lam)

    print("自编算法目标值：", our_value)
    print("MOSEK 参考目标值：", reference_value)
    print("目标值绝对差：", abs(our_value - reference_value))
    print("系数距离：", np.linalg.norm(x - x_ref.value))
    
    
    
plt.figure()
plt.semilogy(range(len(residuals)), residuals, label="Decaying step")
plt.axhline(
    tolerance,
    color="red",
    linestyle="--",
    label="Tolerance"
)
plt.xlabel("Iteration k")
plt.ylabel("Fixed-point residual")
plt.title("Australian: LASSO decaying step, lambda = 4.9")
plt.grid(True)
plt.legend()
plt.tight_layout()
output_path = figure_dir / "australian_decay_residual.png"
plt.savefig(output_path, dpi=200)
print("图片已保存到：", output_path)

history_path = result_dir / "australian_decay_history.csv"
np.savetxt(
    history_path,
    np.column_stack((
        np.arange(len(residuals)),
        residuals
    )),
    delimiter=",",
    header="iteration,residual",
    comments=""
)
print("残差历史已保存到：", history_path)
summary_path = result_dir / "australian_decay_result.csv"
with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow([
        "dataset", "model", "step_type", "lambda", "residual_step",
        "initial_step", "decay_power", "tolerance", "max_iterations",
        "iterations", "cpu_seconds", "wall_seconds", "objective",
        "last_recorded_residual", "converged", "mosek_status",
        "reference_objective", "objective_absolute_difference"
    ])
    reference = (
        lasso_value(A, b, x_ref.value, lam)
        if problem.status == cp.OPTIMAL else None
    )
    value = lasso_value(A, b, x, lam)
    writer.writerow([
        "australian_scale", "LASSO", "decay", lam, step,
        step, 0.5, tolerance, max_iterations,
        len(objective_history), cpu_seconds, wall_seconds, value,
        residuals[-1], residuals[-1] < tolerance, problem.status,
        reference, abs(value - reference) if reference is not None else None
    ])
print("结果表已保存到：", summary_path)

plt.show()
