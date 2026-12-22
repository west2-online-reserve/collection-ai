import numpy as np
import matplotlib.pyplot as plt


def logistic(x, L=1, k=1, x0=0):
    return L/(1+np.exp(-k*(x-x0)))


x = np.linspace(-10, 10, 500)
y1 = logistic(x)
y2 = logistic(x, L=2)
y3 = logistic(x, L=0)
y4 = logistic(x, k=2)
y5 = logistic(x, k=0)
y6 = logistic(x, x0=1)
y7 = logistic(x, x0=-1)
plt.figure(figsize=(12, 4))
plt.plot(x, y1, label='')
plt.plot(x, y2, label='L =2')
plt.plot(x, y3, label='L = 0')
plt.plot(x, y4, label='k = 2')
plt.plot(x, y5, label='k = 0')
plt.plot(x, y6, label='x0 = 1')
plt.plot(x, y7, label='x0 = -1')
plt.legend()
plt.show()