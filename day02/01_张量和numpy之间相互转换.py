import torch
import numpy as np

#1.张量->numpy
def demo01():
    t1 = torch.tensor([1,2,3,4,5])
    print(f't1:{t1},type:{type(t1)}')

    #n1 = t1.numpy()                       #共享内存
    n1=t1.numpy().copy()                   #不共享内存
    print(f'n1:{n1},type:{type(n1)}')

    n1[0] = 100
    print(f'n1:{n1}')                     #n1:[100   2   3   4   5]
    print(f't1:{t1}')                     #t1:tensor([1, 2, 3, 4, 5])


#2.numpy->张量
def demo02():
    n1 = np.array([11,22,33])
    print(f'n1:{n1},type:{type(n1)}')

    #t1 = torch.from_numpy(n1).type(torch.float32)   #转换+转类型  type:<class 'torch.Tensor'>
    t1 = torch.from_numpy(n1)                        #共享内存
    print(f't1:{t1},type:{type(t1)}')

    t2 = torch.tensor(n1)                            #不共享内存
    print(f't2:{t2},type:{type(t2)}')                #同上、

    n1[0] = 100
    print(f'n1:{n1}')
    print(f't1:{t1}')
    print(f't2:{t2}')
    '''
    n1:[100  22  33]
    t1:tensor([100,  22,  33], dtype=torch.int32)
    t2:tensor([11,  22,  33], dtype=torch.int32)
    '''


#3.从标量张量(只有1个值的张量)中，提取其内容
def demo03():
    t1 = torch.tensor([100])
    print(f't1:{t1},type:{type(t1)}')         #t1:tensor([100, 200]),type:<class 'torch.Tensor'>

    a = t1.item()
    print(f'a:{a},type:{type(a)}')            #a:100,type:<class 'int'>


#4.测试
if __name__ == '__main__':
    demo01()
    demo02()
    demo03()