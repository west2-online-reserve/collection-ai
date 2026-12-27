import numpy as np
import matplotlib.pyplot as plt

L = 1 # 在图像中的峰值
K = 1 # 越增加，陡峭程度越高，最后趋于一条直线（或者说，三条直线）
X0 = 0 # 根据左加右下减易得其意为图像向右平移的格数

x = np.linspace(-5, 5, 100)
y = L / (1 + np.exp(-1 * K * (x - X0)))

plt.plot(x, y)
plt.show()