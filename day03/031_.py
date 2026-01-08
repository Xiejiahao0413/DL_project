import torch
from torch.utils.data import TensorDataset, DataLoader
from torch import nn, optim
from sklearn.datasets import make_regression
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# 1. 定义函数，创建线性回归样本数据
def create_dataset():
    x, y, coef = make_regression(
        n_samples=100,
        n_features=1,
        noise=10,
        coef=True,
        random_state=3
    )
    # 转换为 PyTorch 张量
    x = torch.tensor(x, dtype=torch.float)
    y = torch.tensor(y, dtype=torch.float)
    return x, y, coef


# 2. 模型训练
def train(x, y, coef):
    # 创建数据集和数据加载器
    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # 创建模型、损失函数和优化器
    model = nn.Linear(1, 1)
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    # 训练参数
    epochs, loss_list, total_loss, total_sample = 100, [], 0.0, 0

    # 训练过程
    for epoch in range(epochs):
        total_loss = 0.0  # 每轮重置总损失
        total_sample = 0  # 每轮重置样本数
        for train_x, train_y in dataloader:
            # 模型预测
            y_pred = model(train_x)
            # 计算损失（注意 train_y 的维度）
            loss = criterion(y_pred, train_y.reshape(-1, 1))
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # 累加损失和样本数
            total_loss += loss.item()
            total_sample += 1

        # 记录每轮的平均损失
        avg_loss = total_loss / total_sample
        loss_list.append(avg_loss)
        print(f'轮数：{epoch + 1}, 平均损失值：{avg_loss:.4f}')

    # 打印最终结果
    print(f'模型参数：权重：{model.weight.item():.4f}, 偏置：{model.bias.item():.4f}')
    print(f'真实系数：{coef:.4f}')  # 对比真实系数

    # 绘制损失函数曲线
    plt.figure()  # 创建新的图形窗口
    plt.plot(range(epochs), loss_list)
    plt.title('损失值曲线变化图')
    plt.xlabel('轮数')
    plt.ylabel('平均损失')
    plt.grid()
    plt.show()

    # 绘制预测值和真实值的关系
    plt.figure()  # 创建新的图形窗口
    # 绘制样本点（散点图）
    plt.scatter(x.numpy(), y.numpy(), label='样本点', alpha=0.6)

    # 模型预测（直接使用模型对整个 x 进行预测）
    y_pred = model(x).detach().numpy()  # 转换为 NumPy 数组

    # 真实值（根据真实系数计算）
    # make_regression 默认生成的 y 是 y = x * coef + noise，没有偏置，所以这里不需要加 14.5
    y_true = x.numpy() * coef

    # 绘制预测值和真实值的折线图
    plt.plot(x.numpy(), y_pred, color='red', label='预测值')
    plt.plot(x.numpy(), y_true, color='green', label='真实值')

    plt.legend()
    plt.title('预测值与真实值对比')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid()
    plt.show()


if __name__ == '__main__':
    x, y, coef = create_dataset()
    train(x, y, coef)