# numpy 基本使用
import numpy as np

# 矩阵创建
data_matrix = np.arange(0, 100).reshape((10, 10))
print(data_matrix)

# 获取中心元素 左开右闭
central_matrix = data_matrix[3:7, 3:7]
print(central_matrix)

# 重置大于 75 的元素值
data_matrix[data_matrix > 75] = 0
print(data_matrix)

# 向量化运算(由于默认是输入的元素类型，这里是 int64, 不能直接乘除小数，必须先转换类型才能进行)
data_matrix = np.array(data_matrix, dtype = np.float32)
data_matrix *= 0.8
print(data_matrix)

# 最大值
max_num = np.amax(data_matrix)
print(max_num)
# 最大值位置 (argmax() 用于获取该元素的一维坐标，从而通过对应数组的形状 shape 来计算该元素的相应维度坐标)
max_place = np.unravel_index(data_matrix.argmax(), data_matrix.shape)
print(max_place)
print(data_matrix.argmax())