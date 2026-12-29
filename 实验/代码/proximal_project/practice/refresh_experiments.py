import os
from project_paths import EXPERIMENT_DIR, configure_mosek_license

configure_mosek_license()
os.environ["MPLBACKEND"] = "Agg"

import runpy
import warnings
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
scripts = [
    "load_bodyfat.py",
    "load_bodyfat_backtracking.py",
    "load_bodyfat_decay.py",
    "load_bodyfat_lambda_0p1.py",
    "load_bodyfat_lambda_0p001_max10000.py",
    "load_bodyfat_lambda_0p001.py",
    "load_australian.py",
    "load_australian_backtracking.py",
    "load_australian_decay.py",
    "load_australian_logistic.py",
    "load_australian_logistic_backtracking.py",
    "load_australian_logistic_decay.py",
    "compare_bodyfat.py",
    "compare_bodyfat_steps.py",
    "compare_australian_steps.py",
    "compare_australian_logistic_steps.py",
    "repeat_timing.py",
    "summarize_results.py"
]

# 批量运行时只保存图片，不弹出窗口。
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive.*")
    for name in scripts:
        print("正在运行：", name, flush=True)
        runpy.run_path(str(folder / name), run_name="__main__")
        plt.close("all")
print("实验和汇总已更新")
