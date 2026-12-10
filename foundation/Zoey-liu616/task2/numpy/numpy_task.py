import numpy as np#导入numpy
data_matrix1=np.arange(0,100)#数组包含0-99的连续整数
data_matrix=data_matrix1.reshape(10,10)#10x10的二维数组
print(data_matrix)

middle = data_matrix[3:7,3:7]#找4x4的中间矩阵
print(middle)

data_matrix[data_matrix>75]=0#找出大于75的数然后置0
print(data_matrix)

data_matrix=data_matrix.astype(float)#把整数转变为浮点数
data_matrix*=0.8
print(data_matrix)


max_index = np.argmax(data_matrix)  #数组展平之后找出最大值的索引
max_position=np.unravel_index(max_index, data_matrix.shape)#根据索引找出最大值在原数组中的位置
print(data_matrix.max())#最终矩阵中的最大值
print(max_position)#最大值再矩阵中的行列索引



