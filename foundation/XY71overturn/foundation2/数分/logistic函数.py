import numpy as np
import matplotlib.pyplot as plt

def logistic(x,L,k,x0):
    return L/(1+np.exp(-k*(x-x0)))

x = np.linspace(-6,6,1000)
plt.rcParams["font.family"] = ["Microsoft YaHei", "sans-serif"]

params=[
    (1,1,0),
    (2,1,0),
    (1,2,0),
    (1,1,2),
    (2,2,-2)
]

for L,k,x0 in params:
    y = logistic(x=x,L=L,k=k,x0=x0)
    plt.plot(x,y,color='#8f09D7',linewidth=2)



plt.title("Logistic Function")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True,linestyle='--',alpha=0.5)

plt.text(-6,1.75,'L影响曲线峰值，k影响曲线陡峭程度，x0影响k/2值出现的横坐标')
plt.legend()

# plt.axhline(y=0.5, color='gray', linestyle='--')
# plt.axvline(x=0, color='gray', linestyle='--')
# plt.scatter(0, 0.5, color='red', s=50, zorder=5)

plt.show()