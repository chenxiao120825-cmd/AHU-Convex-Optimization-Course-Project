import numpy as np

initial_step = 0.0012715404850818194

for k in [0, 3, 99]:
    current_step = initial_step / np.sqrt(k + 1)
    print("k：", k, "步长：", current_step)