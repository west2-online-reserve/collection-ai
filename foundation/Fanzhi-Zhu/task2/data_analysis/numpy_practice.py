"""NumPy 基本操作、广播和向量化距离计算。"""

import numpy as np

np.set_printoptions(precision=3, suppress=True)

# 作业 3.1：10x10 矩阵。
data_matrix = np.arange(100).reshape(10, 10)
print("矩阵：\n", data_matrix)

# 中心 4x4。
center = data_matrix[3:7, 3:7]
print("中心 4x4：\n", center)

# 大于 75 的数改成 0。
data_matrix[data_matrix > 75] = 0
print("大于 75 改成 0：\n", data_matrix)

# 整数数组不能直接乘小数，先转成浮点数，再原地乘 0.8。
data_matrix = data_matrix.astype(float)
data_matrix *= 0.8
print("乘 0.8 后：\n", data_matrix)

# 最大值和位置。
print("最大值：", data_matrix.max())
print("位置：", np.unravel_index(np.argmax(data_matrix), data_matrix.shape))

# 作业 3.2：生成 A、B 两组点。
np.random.seed(0)
points_A = np.random.randint(0, 101, size=(5, 2))
points_B = np.random.randint(0, 101, size=(8, 2))
print("A：\n", points_A)
print("B：\n", points_B)

# 用广播算距离，不写循环。
diff = points_A[:, np.newaxis, :] - points_B[np.newaxis, :, :]
distance_matrix = np.sqrt(np.sum(diff ** 2, axis=2))
print("距离矩阵：\n", distance_matrix)

# 每个 A 点到 B 点的最小距离。
print("每个 A 点的最小距离：", np.min(distance_matrix, axis=1))

# 距离至少一个 A 点小于 20 的 B 点下标。
mask = np.any(distance_matrix < 20, axis=0)
print("距离小于 20 的 B 点下标：", np.where(mask)[0])
