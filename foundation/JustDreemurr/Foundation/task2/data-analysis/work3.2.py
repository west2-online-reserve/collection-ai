import numpy as np

points_A = np.random.randint(0, 101, size=(5, 2))
points_B = np.random.randint(0, 101, size=(8, 2))

diff = points_A[:, np.newaxis, :] - points_B[np.newaxis, :, :] # 详见笔记
distance_matrix = np.sqrt(np.sum(diff ** 2, axis = 2))

a_min = distance_matrix.min(axis=1) # axis 指定的是被压缩掉的维度，而不是被保留的维度
print(a_min)

boolean_processed = distance_matrix < 20
any_processed = boolean_processed.any(axis=0)
fourth_result = np.where(any_processed)

print(fourth_result)