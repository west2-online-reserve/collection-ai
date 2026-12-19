import numpy as np

np.set_printoptions(precision=2, suppress=True)   # 让输出整齐一点，只影响打印

# 作业 3.1  numpy 的基本使用
# 第一步 创建数组
print('作业 3.1  numpy 的基本使用')
data_matrix = np.arange(0, 100).reshape(10, 10)

print('\n【第 1 步】创建 data_matrix')
print('形状：', data_matrix.shape, '  元素总数：', data_matrix.size)
print(data_matrix)

# 第二步 提取中心矩阵
start = (10 - 4) // 2

center = data_matrix[start:start + 4, start:start + 4]

print('\n【第 2 步】中心 4×4 子矩阵（起始下标 %d）' % start)
print('形状：', center.shape)
print(center)

# 第三步 找出大于75的元素 并重置为0
mask = data_matrix > 75
print('\n【第 3 步】大于 75 的元素共有 %d 个，已置 0' % mask.sum())

data_matrix[mask] = 0

print(data_matrix)

# 第四步 原地缩放
# 这一步之前必须先转成浮点！
# 因为 data_matrix 现在是整数数组，整数数组原地乘 0.8 会报错 或者截断小数点导致结果错
data_matrix = data_matrix.astype(np.float64)   # 先转 float64
data_matrix *= 0.8                            # 再原地缩放（in-place）

print('\n【第 4 步】转为 %s 后原地乘 0.8' % data_matrix.dtype)
print(data_matrix)

# 第五步 找最大值以及在哪一行

# 要用 unravel_index 把这个一维下标换算回 (行, 列)。
flat = data_matrix.flatten()
flat_idx = np.argmax(flat)
row, col = np.unravel_index(flat_idx, data_matrix.shape)

print('\n【第 5 步】最大值与位置')
print('最大值：', data_matrix.max())
print('位于第 %d 行、第 %d 列（下标从 0 开始）' % (row, col))
print('校验：data_matrix[%d, %d] = %s' % (row, col, data_matrix[row, col]))

# 作业 3.2  广播机制与向量化距离计算
print('\n' + '=' * 60)
print('作业 3.2  广播机制与向量化距离计算')

# ---------- 第 1 步：生成两组随机点 ----------
# (5, 2) 表示 5 个点，每个点 2 个坐标 (x, y)；(8, 2) 是 8 个点。
# 固定随机种子只是为了让每次运行结果一样，方便检查；交作业时去掉也行。
points_A = np.random.randint(0,100,size=(5,2))    
points_B = np.random.randint(0,100,size=(8,2))

print('\n【第 1 步】两组随机点')
print('points_A 形状：', points_A.shape)
print(points_A)
print('points_B 形状：', points_B.shape)
print(points_B)

#  第 2 步：广播算距离矩阵 (5, 8) 
# 直接相减不行：(5,2) 和 (8,2)，最后一维都是 2 能对上，
# 但倒数第二维是 5 和 8，既不相等也不是 1，无法广播。
# 解决：给 A 插一个“行”维度变成 (5,1,2)，给 B 插一个“点”维度变成 (1,8,2)。
# 两个数组在中间那一维是 1 和 8，于是自动扩成 (5,8,2)：
#   diff[i, j] 就是 points_A[i] - points_B[j]，两个坐标的差。
diff = points_A[:, np.newaxis, :] - points_B[np.newaxis, :, :]
print('\n【第 2 步】扩维后相减')
print('diff 形状：', diff.shape)# 得到（5，8，2）

# 把最后一维转化为平方和开根号 从而转化为（5,8）
distance_matrix = np.sqrt((diff ** 2).sum(axis=2))

print('distance_matrix 形状：', distance_matrix.shape)
print(distance_matrix)

# 第 3 步：求每个 A 点到 B 的最近距离
# distance_matrix 是 (5,8)，每一行是一个 A 点到 8 个 B 点的距离，
# 所以对每一行取最小值 = axis=1，结果长度 5。
min_dist = distance_matrix.min(axis=1)

print('\n【第 3 步】每个 A 点到 B 中所有点的最小距离（应为长度 5 的一维数组）')
print('形状：', min_dist.shape)
print(min_dist)

# 第 4 步：复合条件查询
# 要找的是：points_B 中，与 points_A 中“至少一个点”的距离小于 20 的点。
# distance < 20 得到 (5,8) 的布尔矩阵；
# 沿 axis=0（行，也就是 A 点方向）用 any()，意思是“这一列有没有任何一行为 True”；
# 得到长度 8 的布尔数组，再用 where 取出下标。
close_mask = (distance_matrix < 20).any(axis=0)
close_idx = np.where(close_mask)[0]
# advice from deepseek
# 因为返回的是元组
# (array([0, 1, ...]), array([2, 0, ...]))   行下标, 列下标 所以后面加一个[0]代表只取第一部分


print('\n【第 4 步】与至少一个 A 点距离小于 20 的 B 点')
print('布尔掩码：', close_mask)
print('下标：', close_idx)
print('这些点：')
print(points_B[close_idx] if close_idx.size > 0 else '本次随机数据里没有满足条件的点')