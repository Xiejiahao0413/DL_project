import torch
import matplotlib.pyplot as plt

# 设置中文字体（解决matplotlib显示中文乱码问题）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# 创建1行2列的子图，设置画布大小让图像更清晰
_, axes = plt.subplots(1, 2, figsize=(12, 5))

# 生成x轴数据：从-20到20，共1000个点
x = torch.linspace(-20, 20, 1000)
# 计算Sigmoid函数值
y = torch.sigmoid(x)

# 第一个子图：绘制Sigmoid函数曲线
axes[0].plot(x.numpy(), y.numpy(), color='blue', linewidth=2)
axes[0].grid(True, alpha=0.3)  # 添加网格，设置透明度让图像更美观
axes[0].set_title('Sigmoid函数图像', fontsize=12)
axes[0].set_xlabel('x', fontsize=10)
axes[0].set_ylabel('σ(x)', fontsize=10)
# 设置y轴范围，突出Sigmoid的0-1特性
axes[0].set_ylim(-0.1, 1.1)

# 第二个子图：绘制Sigmoid函数的导数（可选，丰富可视化内容）
y_deriv = y * (1 - y)  # Sigmoid导数公式：σ'(x) = σ(x)*(1-σ(x))
axes[1].plot(x.numpy(), y_deriv.numpy(), color='red', linewidth=2)
axes[1].grid(True, alpha=0.3)
axes[1].set_title('Sigmoid函数的导数图像', fontsize=12)
axes[1].set_xlabel('x', fontsize=10)
axes[1].set_ylabel('σ\'(x)', fontsize=10)
axes[1].set_ylim(-0.05, 0.3)

# 调整子图间距，避免标题重叠
plt.tight_layout()
# 显示图像
plt.show()