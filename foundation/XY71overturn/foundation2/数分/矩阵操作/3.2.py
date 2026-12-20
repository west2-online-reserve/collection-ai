import numpy as np

np.random.seed(42)

points_A = np.random.randint(0, 101, size=(5, 2))
points_B = np.random.randint(0, 101, size=(8, 2))

A = points_A[:, np.newaxis, :]
B = points_B[np.newaxis, :, :]

diff = A - B


squared = diff ** 2

sum_squared = squared.sum(axis = 2)

distance_matrix = np.sqrt(sum_squared)

AtoB_mindistances = distance_matrix.min(axis = 1)
AtoB_mindistances_index = distance_matrix.argmin(axis = 1)

append_matrix = distance_matrix < 20

BtoA_result = np.any(append_matrix, axis = 0)

BtoA_result_index = np.where(BtoA_result)[0]

print(BtoA_result_index)
print(AtoB_mindistances)
print(AtoB_mindistances_index)
