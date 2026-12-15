import matplotlib.pyplot as plt
import numpy as np

plt.xlabel("x")
plt.ylabel("fx")
x = np.linspace(0, 10, 500)

item = input('请输入比较对象(L/k/x0):')

if item == 'L':
    L1 = 1
    L2 = 5
    L3 = 10
    L4 = 50
    y = L1 / (1 + np.exp(-1 * (x - 0)))
    plt.plot(x, y)
    y = L2 / (1 + np.exp(-1 * (x - 0)))
    plt.plot(x, y)
    y = L3 / (1 + np.exp(-1 * (x - 0)))
    plt.plot(x, y)
    y = L4 / (1 + np.exp(-1 * (x - 0)))
    plt.plot(x, y)
    plt.show()
elif item == 'k':
    k1 = 1
    k2 = 5
    k3 = 10
    k4 = 20
    L = 1
    y = L / (1 + np.exp(-k1 * x))
    plt.plot(x, y)
    y = L / (1 + np.exp(-k2 * x))
    plt.plot(x, y)
    y = L / (1 + np.exp(-k3 * x))
    plt.plot(x, y)
    y = L / (1 + np.exp(-k4 * x))
    plt.plot(x, y)
    plt.show()

elif item == 'x0':
    x0 = 0
    x02 = 1
    x03 = 5
    x04 = 10
    L = 1
    k = 1
    y = L / (1 + np.exp(-k * (x - x0)))
    plt.plot(x, y)
    y = L / (1 + np.exp(-k * (x - x02)))
    plt.plot(x, y)
    y = L / (1 + np.exp(-k * (x - x03)))
    plt.plot(x, y)
    y = L / (1 + np.exp(-k * (x - x04)))
    plt.plot(x, y)
    plt.show()


else:
    print('不存在相应变量')


