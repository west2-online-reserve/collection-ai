"""绘制 Logistic 函数，并比较 L、k、x0 三个参数的影响。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# 让图中的中文正常显示。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False


def logistic(x, L, k, x0):
    """Logistic 函数：L / (1 + exp(-k * (x - x0)))。"""
    return L / (1 + np.exp(-k * (x - x0)))


x = np.linspace(-10, 10, 500)

# 1. 标准 Logistic 函数：L=1，k=1，x0=0。
plt.figure(figsize=(7, 4))
plt.plot(x, logistic(x, 1, 1, 0), linewidth=2)
plt.axhline(0.5, color="gray", linestyle="--")
plt.axvline(0, color="gray", linestyle="--")
plt.title("标准 Logistic 函数（L=1, k=1, x0=0）")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.ylim(0, 1.05)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "logistic_standard.png", dpi=150)
plt.close()

# 2. 比较不同参数下的曲线。
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for L in [0.5, 1, 2]:
    axes[0].plot(x, logistic(x, L, 1, 0), label="L=" + str(L))
axes[0].set_title("不同 L：改变最大值")

for k in [0.5, 1, 2]:
    axes[1].plot(x, logistic(x, 1, k, 0), label="k=" + str(k))
axes[1].set_title("不同 k：改变曲线的陡峭程度")

for x0 in [-3, 0, 3]:
    axes[2].plot(x, logistic(x, 1, 1, x0), label="x0=" + str(x0))
axes[2].set_title("不同 x0：左右平移曲线")

for ax in axes:
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle("Logistic 函数参数比较")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "logistic_parameters.png", dpi=150)
plt.close()

print("已生成 logistic_standard.png 和 logistic_parameters.png")
