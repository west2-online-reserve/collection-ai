import numpy as np

data_matrix = np.arange(0, 100).reshape(10, 10)

sub_matrix = data_matrix[3:7, 3:7]

located_boolean = data_matrix > 75

data_matrix[located_boolean] = 0

data_matrix = data_matrix.astype(np.float64) # 转换为float
data_matrix *= 0.8

max_val = data_matrix.max()

max_arg_flat = np.argmax(data_matrix)
max_arg = np.unravel_index(max_arg_flat, data_matrix.shape)

print(f"最大值是{max_val}")
print(f"最大值索引是{tuple(map(int, max_arg))}")