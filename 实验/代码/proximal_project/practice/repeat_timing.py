import os
from project_paths import EXPERIMENT_DIR, configure_mosek_license

configure_mosek_license()

import csv
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import cvxpy as cp
from sklearn.datasets import load_svmlight_file
from lasso_solver import (
    solve_lasso_fixed, solve_lasso_backtracking, solve_lasso_decay,
    lasso_value, lasso_gradient, soft_threshold
)
from logistic_solver import (
    solve_logistic_fixed, solve_logistic_backtracking, solve_logistic_decay,
    logistic_value, logistic_gradient
)

experiment_dir = Path(__file__).resolve().parents[3]
run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
result_dir = experiment_dir / "结果" / "重复计时" / run_id
result_dir.mkdir(parents=True, exist_ok=False)

repeats = 5
tolerance = 1e-6
max_iterations = 10000
lambda_ratio = 0.01

cases = [
    ("bodyfat_scale", "bodyfat", "LASSO"),
    ("australian_scale", "australian", "LASSO"),
    ("australian_scale", "australian", "Logistic_L1")
]

raw_rows = []
summary_rows = []

for dataset, folder, model in cases:
    data_path = experiment_dir / "数据集" / folder / dataset
    A, b = load_svmlight_file(str(data_path))
    m, n = A.shape
    L_upper = float(A.multiply(A).sum())
    lambda_max = float(np.max(np.abs(A.T @ b)))

    if model == "LASSO":
        objective = lasso_value
        gradient = lasso_gradient
        methods = [
            ("fixed", solve_lasso_fixed),
            ("backtracking", solve_lasso_backtracking),
            ("decay", solve_lasso_decay)
        ]
    else:
        if not np.array_equal(np.unique(b), [-1.0, 1.0]):
            raise ValueError("Logistic 标签需要为 -1 和 +1")
        L_upper = L_upper / (4 * m)
        lambda_max = lambda_max / (2 * m)
        objective = logistic_value
        gradient = logistic_gradient
        methods = [
            ("fixed", solve_logistic_fixed),
            ("backtracking", solve_logistic_backtracking),
            ("decay", solve_logistic_decay)
        ]

    step = 1.0 / L_upper
    lam = lambda_ratio * lambda_max

    # 参考求解不放在计时范围内。
    x_ref = cp.Variable(n)
    if model == "LASSO":
        loss = 0.5 * cp.sum_squares(A @ x_ref - b)
    else:
        loss = cp.sum(cp.logistic(-cp.multiply(b, A @ x_ref))) / m
    problem = cp.Problem(cp.Minimize(loss + lam * cp.norm1(x_ref)))
    problem.solve(solver=cp.MOSEK)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"参考求解状态异常：{problem.status}")
    reference = objective(A, b, x_ref.value, lam)

    for method, solver in methods:
        print(dataset, model, method, flush=True)
        # 预运行一次，不计入下面五次计时。
        solver(A, b, lam, step, tolerance, max_iterations)
        wall_times = []
        cpu_times = []
        method_rows = []
        for repeat in range(1, repeats + 1):
            cpu_start = time.process_time()
            wall_start = time.perf_counter()
            x, objective_history, residuals = solver(
                A, b, lam, step, tolerance, max_iterations
            )
            wall_seconds = time.perf_counter() - wall_start
            cpu_seconds = time.process_time() - cpu_start

            value = objective(A, b, x, lam)
            check_point = soft_threshold(x - step * gradient(A, b, x), step * lam)
            final_residual = np.linalg.norm(check_point - x) / step
            if not np.isfinite([value, residuals[-1], final_residual]).all():
                raise RuntimeError("结果包含非有限数值")
            if not np.isclose(residuals[-1], final_residual, rtol=1e-10, atol=1e-12):
                raise RuntimeError("记录残差与返回解残差不一致")
            if not np.isclose(objective_history[-1], value, rtol=1e-12, atol=1e-12):
                raise RuntimeError("记录目标值与返回解目标值不一致")
            converged = final_residual < tolerance
            row = {
                "run_id": run_id, "dataset": dataset, "model": model,
                "method": method, "repeat": repeat, "samples": m,
                "features": n, "lambda_ratio": lambda_ratio, "lambda": lam,
                "residual_step": step, "tolerance": tolerance,
                "max_iterations": max_iterations, "initial_point": "zeros",
                "residual_location": "returned_x",
                "data_scope": "full_dataset", "extra_intercept": False,
                "step_rule": {
                    "fixed": "1/L_upper",
                    "backtracking": "restart=1;shrink=0.5",
                    "decay": "(1/L_upper)/sqrt(k+1)"
                }[method],
                "iterations": len(objective_history), "cpu_seconds": cpu_seconds,
                "wall_seconds": wall_seconds, "objective": value,
                "last_recorded_residual": residuals[-1],
                "returned_x_residual": final_residual,
                "converged": converged,
                "stop_reason": "tolerance" if converged else "max_iterations",
                "mosek_status": problem.status,
                "reference_objective": reference,
                "objective_absolute_difference": abs(value - reference)
            }
            raw_rows.append(row)
            method_rows.append(row)
            wall_times.append(wall_seconds)
            cpu_times.append(cpu_seconds)
            print(f"  第 {repeat} 次：{wall_seconds:.6f} 秒", flush=True)

        if len({(r["iterations"], r["objective"]) for r in method_rows}) != 1:
            raise RuntimeError("重复运行的迭代次数或目标值不一致，需要检查")
        summary = method_rows[-1].copy()
        for key in ["repeat", "cpu_seconds", "wall_seconds"]:
            summary.pop(key)
        summary.update({
            "repeats": repeats, "warmup_runs": 1,
            "cpu_median_seconds": float(np.median(cpu_times)),
            "wall_median_seconds": float(np.median(wall_times)),
            "wall_min_seconds": min(wall_times),
            "wall_max_seconds": max(wall_times)
        })
        summary_rows.append(summary)

        # 每完成一种方法就保存，保留已经完成的记录。
        for name, rows in [("timing_runs.csv", raw_rows), ("timing_summary.csv", summary_rows)]:
            with (result_dir / name).open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

print("重复计时完成，汇总如下：")
for row in summary_rows:
    print(
        row["dataset"], row["model"], row["method"],
        "迭代次数：", row["iterations"],
        "耗时中位数：", round(row["wall_median_seconds"], 6),
        "达到容差：", row["converged"]
    )
print("结果目录：", result_dir)
