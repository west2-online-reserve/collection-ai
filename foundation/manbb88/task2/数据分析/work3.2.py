import numpy as np

#设置数组
points_A = np.random.randint(0, 101, size=(5, 2))
points_B = np.random.randint(0, 101, size=(8, 2))

#计算点集A和点集B之间的欧几里得距离
A = points_A[:, np.newaxis, :]
B = points_B
distances = np.sqrt(np.sum((A - B)**2, axis=2))
print("点集A和点集B之间的欧几里得距离:\n", distances)

# 找到点集A中每个点到点集B的最近距离
min_A_to_B = np.min(distances, axis=1)
print("点集A中每个点到点集B的最近距离:", min_A_to_B)

# 找到点集B中至少一个点的距离小于 20 的所有点的索引
ay = np.any(distances < 20, axis=0)
rb = np.where(ay)[0]
print("点集B中至少有点距离点集A小于20的点的索引:", rb)


