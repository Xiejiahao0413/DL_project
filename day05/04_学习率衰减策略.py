import torch
from torch import optim
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import MultiStepLR


#todo:1.定义函数，演示：等间隔学习率衰减
def dm01():
    #1.定义变量，记录初试的学习率，训练的轮数，每轮训练的批次数
    lr,epochs,iteration = 0.1,200,10

    #2.创建数据集，y_true，x，w
    #真实值
    y_true = torch.tensor([0])
    #输入特征
    x = torch.tensor([1.0],dtype=torch.float32)
    #权重参数w，需要自动微分（求导）
    w = torch.tensor([1.0],requires_grad=True,dtype=torch.float32)

    #3.创建优化器对象，动量法——>加速模型的收敛，减少震荡
    optimizer = optim.SGD(params=[w],lr=lr,momentum = 0.9)

    #4.创建学习率衰减对象
    #思路1：创建等间隔学习率衰减对象
    scheduler = optim.lr_scheduler.StepLR(optimizer,step_size=50,gamma=0.5)

    #5.创建两个列表，分别表示：训练轮数，每轮训练用的学习率
    lr_list,epoch_list = [],[]

    #6.循环遍历训练轮数，进行具体的训练
    for epoch in range(epochs):

        #7.获取当前轮数和学习率，并保存到列表中
        epoch_list.append(epoch)
        lr_list.append(scheduler.get_last_lr())

        #8.循环遍历，每轮每批次进行训练
        for batch in range(iteration):
            #9.先计算预测值，然后基于损失函数计算损失
            y_tred = w * x
            #10.计算损失，最小二乘法
            loss =(y_tred - y_true) ** 2
            #11.梯度清零 + 反向传播 +优化器更新参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        #12.跟新学习率
        scheduler.step()

    #13.打印结果：
    print(f'lr_list:{lr_list}')

    #14.可视化
    #x轴：训练的轮数， y轴：每轮训练用的学习率
    plt.plot(epoch_list,lr_list)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.legend('Multi Step LR Scheduler milestones:[50,150,200]')
    plt.show()

#todo:2.定义函数，演示：指定间隔学习率衰减
def dm02():
    #1.定义变量，记录初试的学习率，训练的轮数，每轮训练的批次数
    lr,epochs,iteration = 0.1,200,10

    #2.创建数据集，y_true，x，w
    #真实值
    y_true = torch.tensor([0])
    #输入特征
    x = torch.tensor([1.0],dtype=torch.float32)
    #权重参数w，需要自动微分（求导）
    w = torch.tensor([1.0],requires_grad=True,dtype=torch.float32)

    #3.创建优化器对象，动量法——>加速模型的收敛，减少震荡
    optimizer = optim.SGD(params=[w],lr=lr,momentum = 0.9)

    #4.创建学习率衰减对象
    #思路1：创建等间隔学习率衰减对象
    #scheduler = optim.lr_scheduler.StepLR(optimizer,step_size=50,gamma=0.5)

    #思路2：创建指定间隔学习率衰减对象
    #定义变量，记录要修改学习率的轮数
    milestones = [50,125,160]
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer,milestones=milestones,gamma=0.5)

    #5.创建两个列表，分别表示：训练轮数，每轮训练用的学习率
    lr_list,epoch_list = [],[]

    #6.循环遍历训练轮数，进行具体的训练
    for epoch in range(epochs):

        #7.获取当前轮数和学习率，并保存到列表中
        epoch_list.append(epoch)
        lr_list.append(scheduler.get_last_lr())

        #8.循环遍历，每轮每批次进行训练
        for batch in range(iteration):
            #9.先计算预测值，然后基于损失函数计算损失
            y_tred = w * x
            #10.计算损失，最小二乘法
            loss =(y_tred - y_true) ** 2
            #11.梯度清零 + 反向传播 +优化器更新参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        #12.跟新学习率
        scheduler.step()

    #13.打印结果：
    print(f'lr_list:{lr_list}')

    #14.可视化
    #x轴：训练的轮数， y轴：每轮训练用的学习率
    plt.plot(epoch_list,lr_list)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.legend('Multi Step LR Scheduler milestones:[50,125,160]')
    plt.show()

#todo:3.定义函数，演示：指数学习率衰减
def dm03():
    #1.定义变量，记录初试的学习率，训练的轮数，每轮训练的批次数
    lr,epochs,iteration = 0.1,200,10

    #2.创建数据集，y_true，x，w
    #真实值
    y_true = torch.tensor([0])
    #输入特征
    x = torch.tensor([1.0],dtype=torch.float32)
    #权重参数w，需要自动微分（求导）
    w = torch.tensor([1.0],requires_grad=True,dtype=torch.float32)

    #3.创建优化器对象，动量法——>加速模型的收敛，减少震荡
    optimizer = optim.SGD(params=[w],lr=lr,momentum = 0.9)

    #4.创建学习率衰减对象
    #思路1：创建等间隔学习率衰减对象
    #scheduler = optim.lr_scheduler.StepLR(optimizer,step_size=50,gamma=0.5)

    #思路2：创建指定间隔学习率衰减对象
    #定义变量，记录要修改学习率的轮数
    # milestones = [50,125,160]
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer,milestones=milestones,gamma=0.5)

    #思路3：创建指数学习率衰减对象
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.95)

    #5.创建两个列表，分别表示：训练轮数，每轮训练用的学习率
    lr_list,epoch_list = [],[]

    #6.循环遍历训练轮数，进行具体的训练
    for epoch in range(epochs):

        #7.获取当前轮数和学习率，并保存到列表中
        epoch_list.append(epoch)
        lr_list.append(scheduler.get_last_lr())

        #8.循环遍历，每轮每批次进行训练
        for batch in range(iteration):
            #9.先计算预测值，然后基于损失函数计算损失
            y_tred = w * x
            #10.计算损失，最小二乘法
            loss =(y_tred - y_true) ** 2
            #11.梯度清零 + 反向传播 +优化器更新参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        #12.跟新学习率
        scheduler.step()

    #13.打印结果：
    print(f'lr_list:{lr_list}')

    #14.可视化
    #x轴：训练的轮数， y轴：每轮训练用的学习率
    plt.plot(epoch_list,lr_list)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.legend('Multi Step LR Scheduler milestones:[50,125,160]')
    plt.show()

#todo:4.测试
if __name__ == '__main__':
    #dm01()
    #dm02()
    dm03()