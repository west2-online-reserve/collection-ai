# 广播机制与向量化距离计算
import numpy as np

# 创建两个数组
points_A = np.random.randint(0, 101, (5, 2))
points_B = np.random.randint(0, 101, (8, 2))
print(points_A)
print(points_B)


# 距离矩阵计算
# 将两个数组插入轴使得二者形状相同
A = points_A.reshape(5, 1, 2)
B = points_B.reshape(1, 8, 2)

# 计算相减部分并平方
diff = A - B
squared_diff = diff ** 2

# 计算平方和， axis = -1 表示沿着最后一个维度求和，没有的话就变成了所有值的总和
sum_squared_diff = np.sum(squared_diff, axis = -1)
# 将每个平方和相加的结果开根号
distance_matrix = np.sqrt(sum_squared_diff)
print(distance_matrix)

# 求取最小值(每一行的最小值) axis =1 表示横着比较, 2 表示保留两位小数
min_distances = np.round(np.min(distance_matrix, axis = 1), 2)
print(min_distances)

# 复合条件查询
# 生成一个布尔表
mask = distance_matrix < 20
# any 用于查询当前对比的维度上有没有 True, 有则返回 True, axis = 0比较每一列，因为是 A*B, 这里比较的是 B 对应的 A 点，所以是比较列而不是行
b_has_close_point = np.any(mask, axis = 0)
# where 找出对应的 True 对应的索引,从 b_has_close_point 这个布尔组得来，因此返回的是一个数组，但是一个多维数组(表现成元组的形式)。而我们的布尔组是一维的，所以返回值加上 [0] 用于从多维数组中提取干净的一维数组，否则就显示为 array([])了
indic = np.where(b_has_close_point)[0]
print(indic)