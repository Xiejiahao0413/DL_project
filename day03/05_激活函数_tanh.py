import torch
import matplotlib.pyplot as plt

# 设置中文字体（解决matplotlib中文显示乱码问题）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# 创建1行2列的子图，设置画布大小保证清晰度
_, axes = plt.subplots(1, 2, figsize=(12, 5))

# 生成x轴数据：范围-10到10（Tanh在这个范围已能体现核心特性），共1000个点
x = torch.linspace(-10, 10, 1000)
# 计算Tanh函数值
y = torch.tanh(x)

# 第一个子图：绘制Tanh函数曲线
axes[0].plot(x.numpy(), y.numpy(), color='blue', linewidth=2)
axes[0].grid(True, alpha=0.3)  # 添加网格并设置透明度
axes[0].set_title('Tanh函数图像', fontsize=12)
axes[0].set_xlabel('x', fontsize=10)
axes[0].set_ylabel('tanh(x)', fontsize=10)
# 设置y轴范围，贴合Tanh的值域（-1到1）
axes[0].set_ylim(-1.1, 1.1)

# 第二个子图：绘制Tanh函数的导数图像
y_deriv = 1 - torch.square(y)  # Tanh导数公式：tanh'(x) = 1 - tanh²(x)
axes[1].plot(x.numpy(), y_deriv.numpy(), color='red', linewidth=2)
axes[1].grid(True, alpha=0.3)
axes[1].set_title('Tanh函数的导数图像', fontsize=12)
axes[1].set_xlabel('x', fontsize=10)
axes[1].set_ylabel('tanh\'(x)', fontsize=10)
# 设置y轴范围，贴合Tanh导数的最大值1
axes[1].set_ylim(-0.1, 1.1)

# 调整子图间距，避免标题/标签重叠
plt.tight_layout()
# 显示图像
plt.show()