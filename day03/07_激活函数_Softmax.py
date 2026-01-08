import torch
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体（解决matplotlib中文显示乱码问题）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


# ---------------------- 1. 定义Softmax可视化的核心逻辑 ----------------------
def visualize_softmax():
    # 创建1行2列的子图，画布大小适配Softmax的多曲线展示
    _, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ===== 场景1：固定维度（3维向量），展示单个值变化对Softmax输出的影响 =====
    # 生成基础向量：[x, 1, -1]，x从-5到5变化，共200个点
    x_range = torch.linspace(-5, 5, 200)
    # 构造3维输入矩阵：每行是 [x, 1, -1]
    inputs = torch.stack([x_range, torch.ones_like(x_range), -torch.ones_like(x_range)], dim=1)
    # 计算Softmax（沿维度1，即对每个向量做Softmax）
    softmax_output = torch.softmax(inputs, dim=1)

    # 绘制第一个子图：3个维度的Softmax输出随x变化
    axes[0].plot(x_range.numpy(), softmax_output[:, 0].numpy(), label='维度1 (x)', color='#1f77b4', linewidth=2)
    axes[0].plot(x_range.numpy(), softmax_output[:, 1].numpy(), label='维度2 (固定值1)', color='#ff7f0e', linewidth=2)
    axes[0].plot(x_range.numpy(), softmax_output[:, 2].numpy(), label='维度3 (固定值-1)', color='#2ca02c', linewidth=2)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title('Softmax(3维向量)：单个维度值变化的影响', fontsize=12)
    axes[0].set_xlabel('维度1的取值', fontsize=10)
    axes[0].set_ylabel('Softmax输出概率', fontsize=10)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=9)

    # ===== 场景2：随机向量的Softmax输出分布 =====
    # 生成100个随机5维向量（值范围-3到3）
    random_inputs = torch.rand(100, 5) * 6 - 3  # 缩放至[-3, 3]
    random_softmax = torch.softmax(random_inputs, dim=1)

    # 绘制第二个子图：随机向量的Softmax输出分布（箱线图）
    axes[1].boxplot(random_softmax.numpy(), patch_artist=True,
                    boxprops=dict(facecolor='lightblue', alpha=0.7),
                    medianprops=dict(color='red', linewidth=2))
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_title('100个随机5维向量的Softmax输出分布', fontsize=12)
    axes[1].set_xlabel('向量维度', fontsize=10)
    axes[1].set_ylabel('Softmax输出概率', fontsize=10)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_xticklabels(['维度1', '维度2', '维度3', '维度4', '维度5'])

    # 调整子图间距
    plt.tight_layout()
    plt.show()


# ---------------------- 2. 执行可视化 ----------------------
if __name__ == '__main__':
    visualize_softmax()