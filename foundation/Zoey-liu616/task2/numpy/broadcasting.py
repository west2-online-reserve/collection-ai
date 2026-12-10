import numpy as np
#数据生成
points_A = np.random.randint(0,101,size=(5,2))
points_B = np.random.randint(0,101,size=(8,2))

points_A_expanded = points_A[:,np.newaxis,:]#在第二个维度上增加一个维度
points_B_expanded = points_B[np.newaxis,:,:]
subtraction=points_A_expanded-points_B_expanded

distance_matrix=np.sqrt(np.sum(subtraction**2,axis=2))
print(distance_matrix)

min_distance=distance_matrix.min(axis=1)
print(min_distance)
print(min_distance.shape)

close_mask=np.any(distance_matrix<20,axis=0)#axis=0消掉行，剩每一列的结果
close_indices=np.where(close_mask==True)[0]
print(close_mask)
print(close_indices)
