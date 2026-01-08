import torch
import matplotlib.pyplot as plt

# 设置中文字体（解决matplotlib中文显示乱码问题）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# 创建1行2列的子图，设置画布大小保证清晰度
_, axes = plt.subplots(1, 2, figsize=(12, 5))

# 生成x轴数据：范围-10到10，共1000个点（覆盖ReLU的核心区间）
x = torch.linspace(-10, 10, 1000)
# 计算ReLU函数值（PyTorch内置ReLU，等价于max(0, x)）
y = torch.relu(x)

# 第一个子图：绘制ReLU函数曲线
axes[0].plot(x.numpy(), y.numpy(), color='blue', linewidth=2)
axes[0].grid(True, alpha=0.3)  # 添加网格并设置透明度
axes[0].set_title('ReLU函数图像', fontsize=12)
axes[0].set_xlabel('x', fontsize=10)
axes[0].set_ylabel('ReLU(x)', fontsize=10)
# 设置y轴范围，贴合ReLU的取值特点
axes[0].set_ylim(-1, 11)
# 标记ReLU的转折点(0,0)，更直观
axes[0].scatter(0, 0, color='red', s=50, zorder=5)

# 第二个子图：绘制ReLU函数的导数图像
# ReLU导数特性：x>0时为1，x<0时为0，x=0处无定义（这里用分段方式绘制）
y_deriv = torch.where(x > 0, torch.ones_like(x), torch.zeros_like(x))
# 处理x=0处的显示（补充一个点，让图像更完整）
y_deriv[x == 0] = 0.5  # 用0.5标记无定义点，仅作可视化
axes[1].plot(x.numpy(), y_deriv.numpy(), color='red', linewidth=2)
axes[1].grid(True, alpha=0.3)
axes[1].set_title('ReLU函数的导数图像', fontsize=12)
axes[1].set_xlabel('x', fontsize=10)
axes[1].set_ylabel('ReLU\'(x)', fontsize=10)
# 设置y轴范围，贴合导数的取值（0/1）
axes[1].set_ylim(-0.1, 1.1)
# 标记x=0处的导数无定义点
axes[1].scatter(0, 0.5, color='blue', s=50, zorder=5, label='x=0处无定义')
axes[1].legend(fontsize=9)

# 调整子图间距，避免标题/标签重叠
plt.tight_layout()
# 显示图像
plt.show()