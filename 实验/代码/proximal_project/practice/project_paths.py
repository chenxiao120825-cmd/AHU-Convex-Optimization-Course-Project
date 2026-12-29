"""实验目录、报告批次和本机许可证设置。"""

import os
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parents[3]
PROJECT_DIR = EXPERIMENT_DIR.parent
REPORT_RUN_ID = "20261219_010950_867058"


def configure_mosek_license():
    """在导入 CVXPY 前调用；优先保留使用者已经设置的许可证路径。"""
    if os.environ.get("MOSEKLM_LICENSE_FILE"):
        return

    # 支持当前电脑的相邻目录，也支持其他电脑常用的个人许可证目录。
    candidates = [
        PROJECT_DIR.parent / "优化求解器MOSEK" / "mosek.lic",
        Path.home() / "mosek" / "mosek.lic",
    ]
    for path in candidates:
        if path.is_file():
            os.environ["MOSEKLM_LICENSE_FILE"] = str(path)
            return
    # 未指定文件时由 MOSEK 使用自身的许可证查找方式。
