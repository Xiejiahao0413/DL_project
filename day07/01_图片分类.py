import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
import torch.optim as optim
from torch.utils.data import DataLoader
import time
from torchsummary import summary


BATCH_SIZE = 8

# todo 1：准备数据集
def create_dataset():
    #参1：数据集路径  参3：数据预处理---张量数据   参4：是否联网下载
    train_dataset = CIFAR10(root='./data',train=True,transform=ToTensor(),download=True)
    test_dataset = CIFAR10(root='./data',train=False,transform=ToTensor(),download=True)
    return train_dataset,test_dataset


# todo 2. 搭建卷积神经网络
class ImageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,6,3,1,0)
        self.pool1 = nn.MaxPool2d(2,2,0)

        self.conv2 = nn.Conv2d(6, 16, 3, 1, 0)
        self.pool2 = nn.MaxPool2d(2, 2, 0)

        self.linear1 = nn.Linear(576,120)
        self.linear2 = nn.Linear(120,84)
        self.output = nn.Linear(84,10)

    def forward(self,x):
        #第1层：卷积层（加权求和）+激励层（激活函数）+池化层（降维）
        # x = self.conv1(x)
        # x = torch.relu(x)
        # x = self.pool1(x)
        x = self.pool1(torch.relu(self.conv1(x)))

        #第2层
        x = self.pool2(torch.relu(self.conv2(x)))
        #细节：全连接层只能处理二维数据，所以要将数据进行拉平（8,16,6,6,）----（8,576）
        #参1：样本数（行数）    参2：列数（特征数），-1表示自动计算
        x = x.reshape(x.size(0),-1)
        #print(f'x.shape:{x.shape}')          #x.shape:torch.Size([8, 576])

        #第3层
        x = torch.relu(self.linear1(x))

        #第4层
        x = torch.relu(self.linear2(x))

        #第5层
        return self.output(x)            #后续使用多分类交叉嫡损失函数CrossEntroyLoss= Softmax()


# todo 3. 模型训练
def train(train_dataset):
    #创建数据加载器，模型对象，损失函数，优化器
    dataloader = DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)
    model = ImageModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),lr=0.001)

    #循环遍历epoch，开始训练每轮的训练动作
    epochs = 100
    for epoch_idx in range(epochs):
        #总损失，总样本数据量，预测正确的样本个数，训练开始时间
        total_loss, total_samples,total_correct,start = 0.0, 0, 0, time.time()
        #遍历数据加载器，获取到每批次的数据
        for x, y in dataloader:
            model.train()
            y_pred = model(x)
            loss = criterion(y_pred,y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            #统计预测正确的样本个数
            # print(torch.argmax(y_pred,dim =-1))
            # print(y)
            # print(torch.argmax(y_pred,dim =-1)== y )
            # print((torch.argmax(y_pred, dim=-1) == y).sum())
            total_correct += (torch.argmax(y_pred,dim = -1)==y).sum()

            #统计当前批次的总损失
            total_loss = loss.item() + len(y)

            #统计当前批次的总样本个数
            total_samples += len(y)

        #打印本轮训练信息
        print(f'epoch:{epoch_idx+1},loss:{total_loss/total_samples:.5f},acc:{total_correct/total_samples:.2f},time:{time.time()-start:.2f}')

    torch.save(model.state_dict(),'./model/image_model.pth')


# todo 4. 模型测试
def evaluate(test_dataset):
    dataloader = DataLoader(test_dataset,batch_size=BATCH_SIZE,shuffle=False)
    model = ImageModel()
    model.load_state_dict(torch.load('./model/image_model.pth'))
    total_correct,total_samples =0,0
    for x,y in dataloader:
        model.eval()
        y_pred = model(x)
        y_pred = torch.argmax(y_pred,dim = -1)
        total_correct += (y_pred == y).sum()
        total_samples += len(y)
    print(f'ACC:{total_correct / total_samples:.2f}')


# todo 5. 测试
if __name__ == '__main__':
    train_dataset,test_dataset = create_dataset()
    # print(f'训练集数据：{train_dataset}')         #Number of datapoints: 50000
    # print(f'测试集数据：{test_dataset}')          #Number of datapoints: 10000
    # print(f'训练集数据：{train_dataset.data.shape}')    #训练集数据：(50000, 32, 32, 3)
    #
    # print(f'数据集类别：{train_dataset.class_to_idx}')
    # #数据集类别：{'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3, 'deer': 4, 'dog': 5, 'frog': 6, 'horse': 7, 'ship': 8, 'truck': 9}
    #
    # plt.figure(figsize = (2,2))
    # plt.imshow(train_dataset.data[11])
    # plt.title(train_dataset.targets[11])
    # plt.show()


    # model = ImageModel()
    # #参2：输入维度（CHW，通道，高，宽）   参3 ：批次大小
    # summary(model,(3,32,32),batch_size=BATCH_SIZE)


    train(train_dataset)

    evaluate(test_dataset)



