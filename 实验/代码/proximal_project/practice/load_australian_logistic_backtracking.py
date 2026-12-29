import os
from project_paths import EXPERIMENT_DIR, configure_mosek_license

configure_mosek_license()


import numpy as np
import cvxpy as cp
import time
import csv
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import load_svmlight_file
from logistic_solver import solve_logistic_backtracking, logistic_value

experiment_dir = Path(__file__).resolve().parents[3]
figure_dir = experiment_dir / "图表" / "Logistic_L1" / "australian"
result_dir = experiment_dir / "结果" / "Logistic_L1" / "australian"
figure_dir.mkdir(parents=True, exist_ok=True)
result_dir.mkdir(parents=True, exist_ok=True)

data_path = experiment_dir / "数据集" / "australian" / "australian_scale"
A, b = load_svmlight_file(str(data_path))
print("数据矩阵形状：", A.shape)
print("标签：", np.unique(b))
if not np.array_equal(np.unique(b), [-1.0, 1.0]):
    raise ValueError("当前公式要求标签为 -1 和 +1")

m = A.shape[0]
L_upper = float(A.multiply(A).sum()) / (4 * m)
step = 1.0 / L_upper
lambda_max = np.max(np.abs(A.T @ b)) / (2 * m)
lam = 0.01 * lambda_max
print("L 的上界：", L_upper)
print("残差评估步长：", step)
print("lambda_max：", lambda_max)
print("lambda：", lam)

tolerance = 1e-6
max_iterations = 10000
cpu_start = time.process_time()
wall_start = time.perf_counter()
x, objective_history, residuals = solve_logistic_backtracking(
    A, b, lam, step,
    tolerance=tolerance,
    max_iterations=max_iterations
)
wall_seconds = time.perf_counter() - wall_start
cpu_seconds = time.process_time() - cpu_start
value = logistic_value(A, b, x, lam)
print("CPU 时间（秒）：", cpu_seconds)
print("实际耗时（秒）：", wall_seconds)
print("实际迭代次数：", len(objective_history))
print("最终目标值：", value)
print("最后记录的残差：", residuals[-1])
print("是否达到容差：", residuals[-1] < tolerance)
if residuals[-1] < tolerance:
    print("停止原因：达到残差容差")
else:
    print("停止原因：达到迭代次数上限")

x_ref = cp.Variable(A.shape[1])
problem = cp.Problem(
    cp.Minimize(
        cp.sum(cp.logistic(-cp.multiply(b, A @ x_ref))) / m
        + lam * cp.norm1(x_ref)
    )
)
problem.solve(solver=cp.MOSEK)
print("MOSEK 状态：", problem.status)
reference = None
if problem.status == cp.OPTIMAL:
    reference = logistic_value(A, b, x_ref.value, lam)
    print("MOSEK 参考目标值：", reference)
    print("目标值绝对差：", abs(value - reference))
    print("系数距离：", np.linalg.norm(x - x_ref.value))

plt.figure()
plt.semilogy(range(len(residuals)), residuals, label="Backtracking")
plt.axhline(
    tolerance,
    color="red",
    linestyle="--",
    label="Tolerance",
)
plt.xlabel("Iteration k")
plt.ylabel("Fixed-point residual")
plt.title(f"Australian: Logistic + L1 backtracking, lambda = {lam:.6g}")
plt.grid(True)
plt.legend()
plt.tight_layout()
output_path = figure_dir / "australian_logistic_backtracking_residual.png"
plt.savefig(output_path, dpi=200)
print("图片已保存到：", output_path)

history_path = result_dir / "australian_logistic_backtracking_history.csv"
np.savetxt(
    history_path,
    np.column_stack((np.arange(len(residuals)), residuals)),
    delimiter=",",
    header="iteration,residual",
    comments=""
)
print("残差历史已保存到：", history_path)

summary_path = result_dir / "australian_logistic_backtracking_result.csv"
with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow([
        "dataset", "model", "step_type", "lambda", "residual_step", "initial_step", "shrink_factor",
        "tolerance", "max_iterations", "iterations", "cpu_seconds",
        "wall_seconds", "objective", "last_recorded_residual",
        "converged", "mosek_status", "reference_objective",
        "objective_absolute_difference"
    ])
    writer.writerow([
        "australian_scale", "Logistic_L1", "backtracking", lam, step, 1.0, 0.5,
        tolerance, max_iterations, len(objective_history), cpu_seconds,
        wall_seconds, value, residuals[-1], residuals[-1] < tolerance,
        problem.status, reference,
        abs(value - reference) if reference is not None else None
    ])
print("结果表已保存到：", summary_path)
plt.show()
