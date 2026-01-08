import torch
import matplotlib.pyplot as plt

_,axes = plt.subplots(1,2)
x = torch.linspace(-20,20,1000)
y = torch.sigmoid(x)
axes[0].plot(x,y)
axes[0].grid()
axes[0].set_title('Sigmoid函数图像')