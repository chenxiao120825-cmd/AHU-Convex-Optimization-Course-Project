from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

experiment_dir = Path(__file__).resolve().parents[3]
result_dir = experiment_dir / "结果" / "LASSO" / "bodyfat"
figure_dir = experiment_dir / "图表" / "LASSO" / "bodyfat"
figure_dir.mkdir(parents=True, exist_ok=True)

files = [
    ("bodyfat_result_lambda_0p1_history.csv", "0.1"),
    ("bodyfat_result_history.csv", "0.01"),
    ("bodyfat_result_lambda_0p001_max30000_history.csv", "0.001")
]

plt.figure()

for filename, ratio in files:
    data = np.loadtxt(
        result_dir / filename,
        delimiter=",",
        skiprows=1
    )

    plt.semilogy(
        data[:, 0],
        data[:, 1],
        label=f"lambda / lambda_max = {ratio}",
    )

plt.axhline(1e-6, color="red", linestyle="--", label="Tolerance")

plt.xlabel("Iteration k")
plt.ylabel("Fixed-point residual")
plt.title("Bodyfat: comparison of regularization strengths")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(figure_dir / "bodyfat_lambda_comparison.png", dpi=200)
plt.show()