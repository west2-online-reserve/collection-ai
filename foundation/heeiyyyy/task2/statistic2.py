import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False


def logistic(x, L=1.0, k=1.0, x0=0.0):
    return L / (1 + np.exp(-k * (x - x0)))

x = np.linspace(-10, 10, 400) #取多点相对平滑一些

y = logistic(x, L=1, k=1, x0=0)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, y, color='#2E5EAA', linewidth=2, label='L=1, k=1, x0=0')

# 两条参考线：饱和值 L 和中间值 L/2，方便看出曲线在往哪收
ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.8)# 水平线
ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8)
ax.axvline(0, color='gray', linestyle=':', linewidth=0.8)   # 竖直线

ax.set_title('标准 Logistic 函数（L=1, k=1, x0=0）')
ax.set_xlabel('x')
ax.set_ylabel('f(x)')
ax.legend()
ax.grid(alpha=0.3, linestyle=':')

plt.tight_layout()# 自动调整间距防止文字重叠
plt.savefig('图1_标准Logistic曲线.png', dpi=300, bbox_inches='tight')
plt.show()

# 下面开始改变参数

fig, axes = plt.subplots(2, 2, figsize=(10, 7))

# ---- (1) 改变 L：最高点抬高 ----
ax = axes[0, 0]
for L, color in [(0.5, '#27AE60'), (1.0, '#2E5EAA'), (2.0, '#C0392B')]:
    ax.plot(x, logistic(x, L=L), color=color, linewidth=1.6, label='L=%s' % L)
ax.set_title('改变 L')
ax.set_xlabel('x')
ax.set_ylabel('f(x)')
ax.grid(alpha=0.3, linestyle=':')
ax.legend(loc='center right', fontsize=8)

# ---- (2) 改变 k：陡峭程度 ----
ax = axes[0, 1]
for k, color in [(0.4, '#8E44AD'), (1.0, '#2E5EAA'), (4.0, '#E67E22')]:
    ax.plot(x, logistic(x, k=k), color=color, linewidth=1.6, label='k=%s' % k)
ax.set_title('改变 k')
ax.set_xlabel('x')
ax.set_ylabel('f(x)')
ax.grid(alpha=0.3, linestyle=':')
ax.legend(fontsize=8)

# ---- (3) 改变 x0：左右平移 ----
ax = axes[1, 0]
for x0, color in [(-3.0, '#16A085'), (0.0, '#2E5EAA'), (3.0, '#D35400')]:
    ax.plot(x, logistic(x, x0=x0), color=color, linewidth=1.6, label='x0=%s' % x0)
ax.set_title('改变 x0')
ax.set_xlabel('x')
ax.set_ylabel('f(x)')
ax.grid(alpha=0.3, linestyle=':')
ax.legend(fontsize=8)


plt.tight_layout()
plt.savefig('图2_参数对Logistic曲线的影响.png', dpi=300, bbox_inches='tight')
plt.show()

print('\n参数对函数形状的影响：')
print('1. L 控制曲线的上限（饱和值），L 变大整条曲线被抬高，形状不变；')
print('2. k 控制陡峭程度，k 越大中间那一段越接近竖直，k 很小时曲线接近于一条斜线；')
print('3. x0 控制中点位置，x0 变大曲线整体右移，x0 变小向左移；')
