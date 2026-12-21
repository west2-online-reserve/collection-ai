import numpy as np
import matplotlib.pyplot as plt
L=1
k=1
x0=0
x = np.linspace(-10, 10, 1000)
num1=np.exp(-k*(x-x0))
Y =L/(1+num1) 

Y1=2/(1+num1)#改变L值
Y2=3/(1+num1)

Y3=L/(1+np.exp(-2*k*(x-x0)))#改变k值
Y4=L/(1+np.exp(-0.5*k*(x-x0)))

Y5=L/(1+np.exp(-k*(x-x0-2)))#改变x0值
Y6=L/(1+np.exp(-k*(x-x0+2)))

fig,ax=plt.subplots()
ax.plot(x,Y,label=('L=1,k=1,x0=0'))
ax.plot(x,Y1,label=('L=2,k=1,x0=0'))
ax.plot(x,Y2,label=('L=3,k=1,x0=0'))
ax.plot(x,Y3,label=('L=1,k=2,x0=0'))
ax.plot(x,Y4,label=('L=1,k=0.5,x0=0'))
ax.plot(x,Y5,label=('L=1,k=1,x0=2'))
ax.plot(x,Y6,label=('L=1,k=1,x0=-2'))
ax.legend()

ax.set_title("Logistic Curves")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.grid(True)
plt.show()
#其他条件相同时，L越大，最大值越大
#其他条件相同时，k越大，变化速率越快，图线越陡峭
#其他条件相同时，x0越大，图线向右平移
