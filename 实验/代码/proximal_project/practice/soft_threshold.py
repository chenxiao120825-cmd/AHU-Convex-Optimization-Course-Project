# import numpy as np

# v = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
# magnitude = np.abs(v)
# print("原数组：", v)
# print("绝对值：", magnitude)

# tau = 1.0
# reduced = np.maximum(magnitude - tau, 0)
# print("缩小后的大小：", reduced)

# # 应用软阈值
# signs = np.sign(v)
# result = signs * reduced
# print("原来的符号：", signs)
# print("软阈值结果：", result)
import numpy as np


def soft_threshold(v, tau):
    magnitude = np.abs(v)
    reduced = np.maximum(magnitude - tau, 0)
    signs = np.sign(v)
    result = signs * reduced
    return result


v = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
answer = soft_threshold(v, 1.0)
print("软阈值结果：", answer)
print("阈值为 0.5：", soft_threshold(v, 0.5))