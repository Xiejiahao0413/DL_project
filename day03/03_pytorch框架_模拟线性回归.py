import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from torch import nn
from torch import optim
from sklearn.datasets import make_regression
import matplotlib.pyplot as plt


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

#1.定义函数，创建线性回归样本数据
def create_dataset():
    #1.创建数据集对象
    x,y,coef = make_regression(
        n_samples = 100,
        n_features = 1,
        noise = 10,
        coef = True,
        random_state = 3
    )
    print(type(x))              #<class 'numpy.ndarray'>
    #2.把上述对象的数据，封装成张量对象
    x = torch.tensor(x,dtype = torch.float)
    y = torch.tensor(y,dtype = torch.float)
    #3.返回结果
    return x,y,coef

#2.模型训练
def train(x,y,coef):
    #1.创建数据集对象，把tensor ->数据集对象 -> 数据集加载器
    dataset = TensorDataset(x,y)
    #2.创建数据集加载器对象
    #参1：数据集对象  参2：批次大小  参3：是否打乱数据（训练集打乱，测试集不打乱）
    dataloader = DataLoader(dataset,batch_size=16,shuffle=True)
    #3. 创建初试的线性回归模型   参1：输入特征维度 参2：输出特征维度
    model = nn.Linear(1,1)
    #4.创建损失函数对象
    criterion = nn.MSELoss()
    #5.创建优化器对象
    # 参1：模型参数    参2：学习率
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    #6.具体的训练过程
    #6.1 定义变量，分别为：训练轮数，每轮损失值，训练总损失值，训练的样本数
    epochs,loss_list,total_loss,total_sample=100,[],0.0,0
    #6.2开始训练，按论训练
    for epoch in range(epochs):
        #6.3每轮都是按批次训练，所以从数据加载器中获取批次数据
        for train_x,train_y in dataloader:
            #6.4模型预测
            y_pred = model(train_x)
            #6.5计算每批次的平均的损失值
            loss = criterion(y_pred,train_y.reshape(-1,1))    #-1自动计算
            #6.6计算总损失和样本批次
            total_loss += loss.item()
            total_sample += 1
            #6.7梯度清零+反向传播+梯度更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            #6.8把每一论的平均损失值，添加到列表中


        loss_list.append(total_loss / total_sample)
        print(f'轮数：{epoch +1},平均损失值：{total_loss / total_sample}')

    #7.打印最终结果
    print(f'{epochs}论的平均损失分别为：{loss_list}')
    print(f'模型参数：权重：{model.weight},偏置：{model.bias}')

    #8绘制损失函数
    plt.plot(range(epochs),loss_list)
    plt.title('损失值曲线变化图')
    plt.grid()
    plt.show()

    #9绘制预测值和真实值的关系
    #9.1绘制样本点分布情况   散点图
    plt.scatter(x,y)
    #9.2 绘制训练模型的预测值
    y_pred = torch.tensor(data=[v * model.weight + model.bias for v in x])
    #9.3计算 真实值
    y_true = torch.tensor(data=[v * coef + 14.5 for v in x])
    #9.4绘制预测值和真实值的折线图
    plt.plot(x,y_pred,color='red',label='预测值')
    plt.plot(x,y_true,color='green',label='真实值')

    plt.legend()
    plt.grid()
    plt.show()

if __name__ == '__main__':
    #添加数据集
    x,y,coef = create_dataset()
    #print(f'x:{x},y:{y},coef:{coef}')

    #模型训练
    train(x,y,coef)




















