import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim                               #优化器
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import time
from torchsummary import summary                          #模型结构可视化

#todo 1 : 定义函数，构建数据集
def create_dataset():
    #1.加载csv文件数据集
    data = pd.read_csv('./data/手机价格预测.csv')
    # print(f"data:{data.head()}")
    # print(f"data:{data.shape}")                       #data:(2000, 21)

    #2.获取x特征列和y标签列
    x,y = data.iloc[:,:-1],data.iloc[:,-1]
    # print(f'x:{x.head()},{x.shape}')
    # print(f'y:{y.head()},{y.shape}')

    #3. 把特征列转成浮点型
    x = x.astype(np.float32)
    y = y.astype(np.int64)
    # print(f'x:{x.head()},{x.shape}')

    #4.切分训练集和测试集   参5:样本的分布（即：参考y的类别进行抽取数据）
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=88,stratify=y)

    transfer = StandardScaler()
    x_train = transfer.fit_transform(x_train)
    x_test = transfer.transform(x_test)

    #5.把数据集封装成张量数据集  思路：数据--张量tensor--数据集TensorDataSet --数据加载器DataLoader
    train_dataset = TensorDataset(torch.tensor(x_train),torch.tensor(y_train.values))
    test_dataset = TensorDataset(torch.tensor(x_test),torch.tensor(y_test.values))

    #6.返回结果
    return train_dataset,test_dataset,x_train.shape[1],len(np.unique(y))


#todo 2 : 搭建神经网络
class PhonePriceModel(nn.Module):
    #1. 在init魔法方法中，初始化父类成员，及搭建神经网络。
    def __init__(self,input_dim,output_dim):
        #1.1 初始化父类成员。
        super().__init__()
        #1.2 搭建神经网络
        self.linear1 = nn.Linear(input_dim,128)
        self.linear2 = nn.Linear(128,256)
        self.linear3 = nn.Linear(256,512)
        self.linear4 = nn.Linear(512,128)
        self.output = nn.Linear(128,output_dim)

    #2.定于前向传播方法 forward（）------加权求和+激活函数
    def forward(self,x):
        #2.1 隐藏层1：加权求和+激活函数（relu）
        # x = self.linear1(x)
        # x = torch.relu(x)
        x = torch.relu(self.linear1(x))
        #2.2 隐藏层2：加权求和+激活函数（relu）
        x = torch.relu(self.linear2(x))
        x = torch.relu(self.linear3(x))
        x = torch.relu(self.linear4(x))
        #2.3 输出层 ： 加权求和+激活函数（softmax）-----这里只需要做加权求和
        # 正常写法，但是不需要，后续用 多分类交叉嫡损失函数CrossEntrpyLoss()，替代
        #CrossEntropyLoss() = softmax()+损失函数
        #x = torch.softmax(self.output(x),dim = 1)
        x = self.output(x)
        #2.4返回处理结果
        return x


#todo 3 : 模型训练
def train(train_dataset,input_dim,output_dim):
    #1. 创建数据加载器，流程：数据---张量---数据集---数据加载器
    #参1：数据集对象（1600条） 参2：每批次数据条数 参3：是否打乱数据（训练集：打乱，测试集：不打乱）
    train_loader = DataLoader(train_dataset,batch_size=16,shuffle=True)
    #2. 创建神经网络模型
    model = PhonePriceModel(input_dim,output_dim)
    #3. 定义损失函数，因为是多分类，这里用的事 多分类交叉嫡损失函数
    criterion = nn.CrossEntropyLoss()
    #4. 创建优化器对象
    optimizer = optim.Adam(model.parameters(),lr = 0.001)
    #5. 模型训练
    #5.1 定义变量，记录训练的总轮数
    epochs = 50
    #5.2 开始每轮的训练
    for epoch in range(epochs):
        #5.2.1 定义变量，记录每轮训练的损失值，训练批次数
        total_loss,batch_num = 0.0,0
        #5.2.2 定义变量，表明训练开始的时间
        start = time.time()
        #5.2.3 开始本轮的 各批次的训练
        for x,y in train_loader:
            #5.2.4 切换模型状态  下面训练模式   model.eval()测试模式
            model.train()
            #5.2.5 模型预测
            y_pred = model(x)
            #5.2.6 计算损失
            loss = criterion(y_pred,y)
            #5.2.7 梯度清零，反向传播，优化参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            #5.2.8 累加损失值
            total_loss += loss.item()   #把本轮的每批次16条的平均损失值累加起来，
            batch_num += 1
        #5.2.4至此，本来训练结束，打印训练信息
        print(f'epoch:{epoch + 1},loss:{total_loss / batch_num:.4f},time:{time.time() - start:.2f}s')
    #6. 走到这里，说明多轮训练已结束，保持模型（参数）
    #参1：模型对象的参数（权重矩阵，偏置矩阵）  参2：模型保存的文件名
    print(f'\n\n模型的参数信息：{model.state_dict()}\n\n')
    torch.save(model.state_dict(),'./model/phone.pth')    #pth,pkl,pickle


#todo 4 : 模型测试
def evaluate(test_dataset,input_dim,output_dim):
    #1.创建神经网络分类对象
    model = PhonePriceModel(input_dim,output_dim)
    #2.加载模型参数
    model.load_state_dict(torch.load('./model/phone.pth'))
    #3. 创建测试集的数据加载器对象
    test_loader = DataLoader(test_dataset,batch_size=8,shuffle=False)
    #4. 定义变量，记录预测正确的样本个数
    correct = 0
    #5. 从数据加载器中，获取每批次的数据
    for x,y in test_loader:
        #5.1 测试模式
        model.eval()

        #5.2 模型预测
        y_pred = model(x)
        # print({y_pred})

        #5.3 根据加权求和，得到类别，用argmax()获取最大值的下标，就是类别
        y_pred = torch.argmax(y_pred,dim = 1)
        #print(f'y:{y}')

        #5.4 统计预测正确的样本个数
        # print(y_pred == y)
        # print((y_pred == y).sum())
        correct += (y_pred == y).sum()

    #6. 走到这里，模型预测预测结束，打印准确率
    print(f'准确率（Accuracy）:{correct / len(test_dataset):.4f}')


#todo 5 : 测试
if __name__ == '__main__':
    #1. 准备数据集
    train_dataset,test_dataset,input_dim,output_dim = create_dataset()
    # print(f"训练集 数据集对象：{train_dataset}")
    # print(f"测试集 数据集对象：{test_dataset}")
    # print(f"输入特征数：{input_dim}")                      #20
    # print(f"输入特征数：{output_dim}")                     #4

    #2. 搭建神经网络模型
    model = PhonePriceModel(input_dim,output_dim)
    # #计算模型参数  参1：model 参2：输入数据的形状（批次大小，输入特征数），每条16条，每条20
    summary(model,input_size=(16,input_dim))

    #3.模型训练
    train(train_dataset,input_dim,output_dim)

    #4. 模型测试
    evaluate(test_dataset,input_dim,output_dim)
