import numpy as np

#设置数组
data_matrix = np.arange(0, 100).reshape(10, 10)

#提取中心4x4区域
center = data_matrix[3:7, 3:7]
print("中心4x4区域:\n", center)

#将大于75的值设置为0
data_matrix[data_matrix > 75] = 0

#将数组中的所有值乘以0.8
data_matrix = data_matrix*0.8

#数据定位
max_value = np.max(data_matrix)
print("最大值:", max_value)

flat_index = np.argmax(data_matrix)
row_index, col_index = np.unravel_index(
    flat_index,
    data_matrix.shape
)
print(f'"最大值索引:", ({row_index}, {col_index})')

