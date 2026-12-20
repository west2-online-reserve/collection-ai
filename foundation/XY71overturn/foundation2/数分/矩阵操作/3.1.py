import numpy as np

a = np.arange(0, 100, 1)

data_matrix = a.reshape(10, 10)

sub_matrix = data_matrix[3:7,3:7]

print(sub_matrix)

data_matrix[data_matrix > 75] = 0

print(data_matrix)

data_matrix = data_matrix.astype(float)

data_matrix *= 0.8

print(data_matrix)

max_value = data_matrix.max()

maxlab = data_matrix.argmax()

row, col = np.unravel_index(maxlab, data_matrix.shape)

print(f"最大值{max_value}在第{row+1}行第{col+1}列。")
print(f"行索引：{row}, 列索引{col}")
