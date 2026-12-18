import numpy as np
import matplotlib.pyplot as plt

def logistic(x, l=1.0, k=1.0, x0=0.0):
    return l / (1.0 + np.exp(-k * (x - x0)))

x = np.linspace(-10, 10, 400)
fig, ax =plt.subplots(2, 2, figsize=(12, 8))

ax[0, 0].plot(x, logistic(x), label='l=1.0, k=1.0, x0=0.0')
ax[0, 0].set_title('f(x) = l / (1 + exp(-k * (x - x0)))')
ax[0, 0].set_xlabel('x')
ax[0, 0].set_ylabel('f(x)')
ax[0, 0].legend(loc='upper left')

for L_val, col in [(0.5, 'r'), (1.0, 'g'), (2.0, 'b')]:
    y = logistic(x, l=L_val)
    ax[0][1].plot(x, y, color=col, label=f'L={L_val}')
ax[0][1].set_title('Effect of L on Logistic Function')
ax[0][1].set_xlabel('x')
ax[0][1].set_ylabel('f(x)')
ax[0][1].legend(loc='upper left')

for k_val, col in [(0.5, 'r'), (1.0, 'g'), (2.0, 'b')]:
    y = logistic(x, k=k_val)
    ax[1][0].plot(x, y, color=col, label=f'k={k_val}')
ax[1][0].set_title('Effect of k on Logistic Function')
ax[1][0].set_xlabel('x')
ax[1][0].set_ylabel('f(x)')
ax[1][0].legend(loc='upper left')

for x0_val, col in [(-2.0, 'r'), (0.0, 'g'), (2.0, 'b')]:
    y = logistic(x, x0=x0_val)
    ax[1][1].plot(x, y, color=col, label=f'x0={x0_val}')
ax[1][1].set_title('Effect of x0 on Logistic Function')
ax[1][1].set_xlabel('x')
ax[1][1].set_ylabel('f(x)')
ax[1][1].legend(loc='upper left')
plt.tight_layout()
plt.show()