"""
张量的基本创建方式
Ctrl+D --> 向下复制
Alt+Shift+鼠标  --> 纵向选择文本
"""

import torch
import numpy as np

#1.定义函数：torch. tensor 根据指定数据创建张量
def demo01():
    #场景1：标量 张量
    t1 = torch.tensor(10)
    print(f't1:{t1},type:{type(t1)}')     #t1:10,type:<class 'torch.Tensor'>
    print('-'*30)

    #场景2：二维列表->张量
    data = [[1,2,3,],[4,5,6]]
    t2 = torch.tensor(data)
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    #场景3：numpy nd数组->张量
    data = np.random.randint(0,10,size=(2,3))
    t3 = torch.tensor(data,dtype=torch.float)
    print(f't3:{t3},type:{type(t3)}')
    print('-' * 30)


#2.定义函数：torch.Tensor 根据形状创建张量,其也可用来创建指定数据的张量
def demo02():
    t1 = torch.Tensor(10)
    print(f't1:{t1},type:{type(t1)}')     #t1:10,type:<class 'torch.Tensor'>
    print('-'*30)

    #场景2：二维列表->张量
    data = [[1,2,3,],[4,5,6]]
    t2 = torch.Tensor(data)
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    #场景3：numpy nd数组->张量
    data = np.random.randint(0,10,size=(2,3))
    t3 = torch.Tensor(data)
    print(f't3:{t3},type:{type(t3)}')
    print('-' * 30)

    #场景4：尝试直接创建指定维数的数组（2列3行）
    data = torch.Tensor(2,3)
    t4 = torch.Tensor(data)
    print(f't4:{t4},type:{type(t4)}')

#3.定义函数：演示torch.IntTensor、torch.FloatTensor、torch.DoubleTensor 创建指定类型的张量
def demo03():
    t1 = torch.IntTensor(10)
    print(f't1:{t1},type:{type(t1)}')     #t1:10,type:<class 'torch.Tensor'>
    print('-'*30)

    #场景2：二维列表->张量
    data = [[1,2,3,],[4,5,6]]
    t2 = torch.IntTensor(data)
    print(f't2:{t2},type:{type(t2)}')    #dtype=torch.int32
    print('-' * 30)

    #场景3：numpy nd数组->张量
    data = np.random.randint(0,10,size=(2,3))
    t3 = torch.IntTensor(data)
    print(f't3:{t3},type:{type(t3)}')
    print('-' * 30)

    #场景4：尝试直接创建指定维数的数组（2列3行）
    data = torch.Tensor(2,3)
    t4 = torch.IntTensor(data)
    print(f't4:{t4},type:{type(t4)}')



if __name__ == '__main__':
    #demo01()
    #demo02()
    demo03()
