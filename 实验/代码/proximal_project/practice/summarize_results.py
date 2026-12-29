import csv
from pathlib import Path
from statistics import median
from project_paths import REPORT_RUN_ID

experiment_dir = Path(__file__).resolve().parents[3]



def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# 报告固定使用已核对的批次，不自动切换到后来新生成的实验结果。
run_id = REPORT_RUN_ID
source_dir = experiment_dir / "结果" / "重复计时" / run_id
summary_path = source_dir / "timing_summary.csv"
runs_path = source_dir / "timing_runs.csv"
if not summary_path.is_file() or not runs_path.is_file():
    raise FileNotFoundError(f"报告批次文件缺失：{source_dir}，请恢复该批次，不要用其他批次替代。")
if len(read_csv(summary_path)) != 9 or len(read_csv(runs_path)) != 45:
    raise RuntimeError(f"报告批次不完整：{run_id}，应包含9组汇总和45次计时。")
output_dir = experiment_dir / "结果" / "实验汇总" / run_id
output_dir.mkdir(parents=True, exist_ok=True)


summary = read_csv(source_dir / "timing_summary.csv")
# 展示时先列 Australian 二分类主要实验，再列 Bodyfat 回归补充实验。
summary.sort(key=lambda row: 0 if row["dataset"] == "australian_scale" else 1)
runs = read_csv(source_dir / "timing_runs.csv")
assert len(summary) == 9
assert len(runs) == 45
methods = {"fixed": "固定", "backtracking": "回溯", "decay": "衰减"}
rows = []
warnings = []
for row in summary:
    selected = [r for r in runs if (r["dataset"], r["model"], r["method"]) ==
                (row["dataset"], row["model"], row["method"])]
    assert len(selected) == 5
    assert abs(median(float(r["wall_seconds"]) for r in selected)
               - float(row["wall_median_seconds"])) < 1e-12
    recorded_ok = float(row["last_recorded_residual"]) < float(row["tolerance"])
    returned_ok = float(row["returned_x_residual"]) < float(row["tolerance"])
    assert recorded_ok == (row["converged"] == "True")
    item = {
        "数据集": row["dataset"], "模型": row["model"],
        "步长": methods[row["method"]], "lambda": row["lambda"],
        "迭代记录数": row["iterations"],
        "CPU时间中位数_秒": row["cpu_median_seconds"],
        "实际耗时中位数_秒": row["wall_median_seconds"],
        "实际耗时最小值_秒": row["wall_min_seconds"],
        "实际耗时最大值_秒": row["wall_max_seconds"],
        "最终目标值": row["objective"],
        "MOSEK目标值": row["reference_objective"],
        "目标值绝对差": row["objective_absolute_difference"],
        "最后记录残差": row["last_recorded_residual"],
        "返回解残差": row["returned_x_residual"],
        "记录残差达标": "是" if recorded_ok else "否",
        "返回解残差达标": "是" if returned_ok else "否",
        "停止原因": "记录残差达到容差" if recorded_ok else "达到迭代上限",
        "重复次数": row["repeats"], "MOSEK状态": row["mosek_status"],
        "来源": str(source_dir / "timing_summary.csv")
    }
    rows.append(item)
    if recorded_ok != returned_ok:
        warnings.append(row)
save_csv(output_dir / "三种步长汇总.csv", rows)

bodyfat_dir = experiment_dir / "结果" / "LASSO" / "bodyfat"
settings = [
    ("bodyfat_result_lambda_0p1.csv", 0.1, 10000),
    ("bodyfat_result.csv", 0.01, 10000),
    ("bodyfat_result_lambda_0p001.csv", 0.001, 10000),
    ("bodyfat_result_lambda_0p001_max30000.csv", 0.001, 30000)
]
lambda_rows = []
for filename, ratio, limit in settings:
    row = read_csv(bodyfat_dir / filename)[0]
    ok = float(row["last_recorded_residual"]) < 1e-6
    lambda_rows.append({
        "数据集": row["dataset"], "模型": "LASSO", "步长": "固定",
        "lambda比例": ratio, "lambda": row["lambda"],
        "最大迭代数": limit, "迭代记录数": row["iterations"],
        "最终目标值": row["objective"],
        "最后记录残差": row["last_recorded_residual"],
        "记录残差达标": "是" if ok else "否",
        "CPU时间_秒": row["cpu_seconds"], "实际耗时_秒": row["wall_seconds"],
        "计时口径": "单次运行，未做重复计时",
        "来源": str(bodyfat_dir / filename)
    })
save_csv(output_dir / "bodyfat正则化参数汇总.csv", lambda_rows)

notes = [
    "# 实验结果核对", "",
    "主要实验使用 Australian 二分类数据，分别求解 LASSO 和 Logistic＋L1，满足任务书对 LIBSVM 二分类问题的要求。Bodyfat 保留连续标签，相关 LASSO 步长和正则化参数实验作为回归补充实验。", "",
    f"三种步长比较使用运行批次：{run_id}。", "",
    "三种步长均使用全部数据、官方 scale 特征、原始标签、零初始点，不添加额外截距。",
    "lambda / lambda_max = 0.01，残差容差为 1e-6，迭代上限为 10000。",
    "每种方法预运行一次，再计时五次；表中报告 CPU 时间和实际耗时中位数。",
    "数据读取、MOSEK 参考求解、输出和绘图不计入算法计时。", "",
    "| 数据集 | 模型 | 步长 | 记录数 | 耗时中位数/秒 | 记录残差达标 | 返回解残差达标 |",
    "|---|---|---|---:|---:|---|---|"
]
for r in rows:
    notes.append(f"| {r['数据集']} | {r['模型']} | {r['步长']} | {r['迭代记录数']} | "
                 f"{float(r['实际耗时中位数_秒']):.6f} | {r['记录残差达标']} | {r['返回解残差达标']} |")
notes += ["", "## 残差记录位置", "",
          "求解器在更新后的点计算残差；每条残差与同一轮目标值对应，最后记录残差与返回解残差一致。",
          f"本批次记录残差与返回解达标状态不一致的组数：{len(warnings)}"]
for r in warnings:
    notes.append(f"- {r['dataset']} / {r['model']} / {r['method']}："
                 f"记录残差 {float(r['last_recorded_residual']):.6e}，"
                 f"返回解残差 {float(r['returned_x_residual']):.6e}。")
notes += ["", "## Bodyfat 回归补充实验：正则化参数", "",
          "正则化参数表中的耗时为单次运行，与五次计时中位数分开报告。",
          "lambda 比例 0.001 同时保留迭代上限 10000 和 30000 的结果，不将它们当成同一配置。",
          "不同 lambda 对应不同目标函数，不能仅根据目标值较低判断哪个模型更好。", "",
          "## 图表位置（先主要实验，后回归补充实验）", ""]
figures = [
    ("LASSO/australian/australian_steps_comparison.png", "Australian LASSO 主要实验三种步长"),
    ("Logistic_L1/australian/australian_logistic_steps_comparison.png", "Australian Logistic 主要实验三种步长"),
    ("LASSO/bodyfat/bodyfat_steps_comparison.png", "Bodyfat 回归补充实验三种步长"),
    ("LASSO/bodyfat/bodyfat_lambda_comparison.png", "Bodyfat 回归补充实验三档正则化参数")
]
for relative, label in figures:
    path = experiment_dir / "图表" / relative
    assert path.is_file(), path
    notes.append(f"- [{label}](../../../图表/{relative})")
(output_dir / "实验结果核对.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
print("已核对：9 组汇总、45 次计时、4 条 Bodyfat 回归补充正则化参数记录、4 张对比图。")
print("记录残差和返回解达标状态不一致的组数：", len(warnings))
print("汇总目录：", output_dir)
