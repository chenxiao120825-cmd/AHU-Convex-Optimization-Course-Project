import os
from project_paths import EXPERIMENT_DIR, configure_mosek_license

configure_mosek_license()

# from sklearn.datasets import load_svmlight_file
# from lasso_solver import solve_lasso, lasso_objective
# import numpy as np

import numpy as np
import cvxpy as cp
from sklearn.datasets import load_svmlight_file
from lasso_solver import solve_lasso_fixed, lasso_value, lasso_line_search
import time
from pathlib import Path

# 图片和表格分开保存；根据脚本位置定位“实验”目录。
experiment_dir = Path(__file__).resolve().parents[3]
figure_dir = experiment_dir / "图表" / "LASSO" / "bodyfat"
result_dir = experiment_dir / "结果" / "LASSO" / "bodyfat"
figure_dir.mkdir(parents=True, exist_ok=True)
result_dir.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import csv
from lasso_solver import solve_lasso_backtracking

data_path = EXPERIMENT_DIR / "数据集" / "bodyfat" / "bodyfat_scale"

A, b = load_svmlight_file(str(data_path))

print("数据矩阵形状：", A.shape)
print("标签形状：", b.shape)
print("前五个标签：", b[:5])
print("矩阵类型：", type(A))

# 用一个安全的上界选择步长，全程保留稀疏矩阵
L_upper = float(A.multiply(A).sum())
step = 1.0 / L_upper

# 选择正则化参数
lambda_max = np.max(np.abs(A.T @ b))
lam = 0.01 * lambda_max

print("L 的上界：", L_upper)
print("步长：", step)
print("lambda_max：", lambda_max)
print("正则化参数：", lam)

tolerance = 1e-6
max_iterations = 10000
#再加入
x_test = np.zeros(A.shape[1])
x_trial, chosen_step = lasso_line_search(
    A, b, x_test, lam, initial_step=1.0
)
print("回溯试验的初始步长：", 1.0)
print("回溯接受的步长：", chosen_step)
tolerance = 1e-6
max_iterations = 10000

# x, objectives, fixed_point_residuals = solve_lasso(
#     A, b, lam, step, tolerance, max_iterations
# )
cpu_start = time.process_time()
wall_start = time.perf_counter()

x, objective_history, residual_history = solve_lasso_backtracking(
    A, b, lam, step, tolerance, max_iterations
)

wall_seconds = time.perf_counter() - wall_start
cpu_seconds = time.process_time() - cpu_start

print("CPU 时间（秒）：", cpu_seconds)
print("实际耗时（秒）：", wall_seconds)


print("实际迭代次数：", len(objective_history))
print("最终目标值：", lasso_value(A, b, x, lam))
print("最后一次记录的残差：", residual_history[-1])
print("最终系数：", x)

if residual_history[-1] < tolerance:
    print("停止原因：达到残差容差")
else:
    print("停止原因：达到迭代次数上限")
    
    
x_mosek = cp.Variable(A.shape[1])

problem = cp.Problem(
    cp.Minimize(
        0.5 * cp.sum_squares(A @ x_mosek - b)
        + lam * cp.norm1(x_mosek)
    )
)

problem.solve(solver=cp.MOSEK)

print("MOSEK 状态：", problem.status)

if problem.status == cp.OPTIMAL:
    our_value = lasso_value(A, b, x, lam)
    reference_value = lasso_value(A, b, x_mosek.value, lam)

    print("MOSEK 解的目标值：", reference_value)
    print("目标值绝对差：", abs(our_value - reference_value))
    print("系数距离：", np.linalg.norm(x - x_mosek.value))
    
    
iterations = range(len(residual_history))

plt.figure()
plt.semilogy(iterations, residual_history)
plt.axhline(
    tolerance,
    color="red",
    linestyle="--",
    label="Tolerance"
)

plt.xlabel("Iteration k")
plt.ylabel("Fixed-point residual")
plt.title("Bodyfat: LASSO with backtracking")
plt.grid(True)
plt.legend()
plt.tight_layout()

output_path = figure_dir / "bodyfat_backtracking_residual.png"
plt.savefig(output_path, dpi=200)

print("残差曲线已保存到：", output_path)
result_path = result_dir / "bodyfat_backtracking_result.csv"

history_path = result_path.with_name(
    result_path.stem + "_history.csv"
)
np.savetxt(
    history_path,
    np.column_stack((
        np.arange(len(residual_history)),
        residual_history
    )),
    delimiter=",",
    header="iteration,residual",
    comments=""
)

with result_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)

    writer.writerow([
        "dataset", "lambda", "step", "iterations",
        "cpu_seconds", "wall_seconds",
        "objective", "last_recorded_residual"
    ])

    writer.writerow([
        "bodyfat_scale", lam, step, len(objective_history),
        cpu_seconds, wall_seconds,
        lasso_value(A, b, x, lam),
        residual_history[-1]
    ])

print("结果表已保存到：", result_path)
plt.show()
