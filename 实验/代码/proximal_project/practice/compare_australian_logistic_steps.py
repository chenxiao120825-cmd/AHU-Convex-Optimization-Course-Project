from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

experiment_dir = Path(__file__).resolve().parents[3]
result_dir = experiment_dir / "结果" / "Logistic_L1" / "australian"
figure_dir = experiment_dir / "图表" / "Logistic_L1" / "australian"
figure_dir.mkdir(parents=True, exist_ok=True)

files = [("australian_logistic_fixed_history.csv", "Fixed step"),("australian_logistic_backtracking_history.csv", "Backtracking"),("australian_logistic_decay_history.csv", "Decaying step")]

tolerance = 1e-6
plt.figure()

for filename, method in files:
    data = np.loadtxt(
        result_dir / filename,
        delimiter=",",
        skiprows=1
    )
    plt.semilogy(data[:, 0], data[:, 1], label=method)
    print(method)
    print("记录次数：", len(data))
    print("最后记录的残差：", data[-1, 1])
    print("是否达到容差：", data[-1, 1] < tolerance)

plt.axhline(
    tolerance,
    color="red",
    linestyle="--",
    label="Tolerance"
)
plt.xlabel("Iteration k")
plt.ylabel("Fixed-point residual")
plt.title("Australian: Logistic + L1 step-size comparison\nlambda = 0.00355072")
plt.grid(True)
plt.legend()
plt.tight_layout()

output_path = figure_dir / "australian_logistic_steps_comparison.png"
plt.savefig(output_path, dpi=200)
print("对比图已保存到：", output_path)
plt.show()
