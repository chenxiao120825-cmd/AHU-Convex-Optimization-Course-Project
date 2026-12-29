from pathlib import Path
import numpy as np
from sklearn.datasets import load_svmlight_file
from logistic_solver import logistic_loss, logistic_value, logistic_gradient

experiment_dir = Path(__file__).resolve().parents[3]
data_path = experiment_dir / "数据集" / "australian" / "australian_scale"
A, b = load_svmlight_file(str(data_path))

print("数据矩阵形状：", A.shape)
print("标签：", np.unique(b))
if not np.array_equal(np.unique(b), [-1.0, 1.0]):
    raise ValueError("当前公式要求标签为 -1 和 +1")

x_zero = np.zeros(A.shape[1])
print("零向量处的损失：", logistic_loss(A, b, x_zero))
print("log(2)：", np.log(2))
assert np.isclose(logistic_loss(A, b, x_zero), np.log(2))
assert np.isclose(logistic_value(A, b, x_zero, 0.1), np.log(2))

rng = np.random.default_rng(42)
errors = []
for k in range(3):
    x = rng.normal(size=A.shape[1])
    direction = rng.normal(size=A.shape[1])
    direction = direction / np.linalg.norm(direction)
    gradient = logistic_gradient(A, b, x)
    exact = gradient @ direction
    print("检查方向：", k + 1)
    for h in [1e-4, 1e-5, 1e-6]:
        difference = (logistic_loss(A, b, x + h * direction)- logistic_loss(A, b, x - h * direction)) / (2 * h)
        error = abs(difference - exact)
        errors.append(error)
        print(f"h = {h:.0e}，方向导数误差 = {error:.3e}")

assert max(errors) < 1e-6, "梯度检查未通过"



x_large = np.linspace(-1000, 1000, A.shape[1])
assert np.isfinite(logistic_loss(A, b, x_large))
assert np.isfinite(logistic_gradient(A, b, x_large)).all()
print("梯度数值检查通过")
print("大数值输入检查通过")
