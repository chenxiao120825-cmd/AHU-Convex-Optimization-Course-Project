from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

experiment_dir = Path(__file__).resolve().parents[3]
result_dir = experiment_dir / "结果" / "LASSO" / "bodyfat"
figure_dir = experiment_dir / "图表" / "LASSO" / "bodyfat"
figure_dir.mkdir(parents=True, exist_ok=True)

files = [
    ("bodyfat_result_history.csv", "Fixed step"),
    ("bodyfat_backtracking_result_history.csv", "Backtracking"),
    ("bodyfat_decay_result_history.csv", "Decaying step")
]

plt.figure()

for filename, method in files:
    data = np.loadtxt(
        result_dir / filename,
        delimiter=",",
        skiprows=1
    )

    plt.semilogy(
        data[:, 0],
        data[:, 1],
        label=method
    )

plt.axhline(
    1e-6,
    color="red",
    linestyle="--",
    label="Tolerance",
)

plt.xlabel("Iteration k")
plt.ylabel("Fixed-point residual")
plt.title("Bodyfat: comparison of step-size strategies")
plt.grid(True)
plt.legend()
plt.tight_layout()

output_path = figure_dir / "bodyfat_steps_comparison.png"
plt.savefig(output_path, dpi=200)

print("对比图已保存到：", output_path)
plt.show()