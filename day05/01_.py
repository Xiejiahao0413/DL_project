import torch
import matplotlib.pyplot as plt
import matplotlib as mpl

# ===================== 解决中文显示问题 =====================
# 设置全局字体（Windows系统优先用微软雅黑，Linux/Mac用思源黑体）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
mpl.rcParams['font.family'] = 'sans-serif'

# 定义全局变量：天数
ELEMENT_NUMBER = 30


def dm02(beta=0.9):
    # 固定随机种子，保证结果可复现
    torch.manual_seed(0)
    # 生成温度数据：正态分布，均值0，标准差10
    temperature = torch.randn(size=[ELEMENT_NUMBER, ]) * 10
    print(f"\n===== beta = {beta} 时的温度数据 =====")
    print(temperature)

    # 计算指数加权平均（Expontial Weighted Average）
    exp_weight_avg = []
    for idx, temp in enumerate(temperature, 1):
        if idx == 1:
            exp_weight_avg.append(temp)
            continue
        # 指数加权平均公式：新值 = 上一轮均值*beta + 当期值*(1-beta)
        new_expt = exp_weight_avg[idx - 2] * beta + (1 - beta) * temp
        exp_weight_avg.append(new_expt)

    # 转换为tensor，方便绘图
    exp_weight_avg = torch.tensor(exp_weight_avg)
    days = torch.arange(1, ELEMENT_NUMBER + 1, 1)

    # 绘制图表：原始温度 + 指数加权平均
    plt.figure(figsize=(12, 6))
    # 原始温度：红色折线+散点
    plt.plot(days, temperature, color='r', label='原始温度', alpha=0.7)
    plt.scatter(days, temperature, color='r', s=20)
    # 指数加权平均：蓝色折线（更平滑）
    plt.plot(days, exp_weight_avg, color='b', label=f'指数加权平均 (beta={beta})', linewidth=2)

    # 图表美化（中文标签正常显示）
    plt.xlabel('天数', fontsize=12)
    plt.ylabel('温度 (°C)', fontsize=12)
    plt.title(f'{ELEMENT_NUMBER}天温度及指数加权平均 (beta={beta})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xticks(range(0, ELEMENT_NUMBER + 1, 2))
    plt.show()


if __name__ == '__main__':
    # 运行beta=0.5和beta=0.9的两种情况
    dm02(0.5)
    dm02(0.9)