import torch

#1.定义函数，创建线性张量
def demo01():
    t1 = torch.arange(0,10,2)
    print(f't1:{t1},type:{type(t1)}')    #t1:tensor([0, 2, 4, 6, 8]),type:<class 'torch.Tensor'>
    print('-'*30)

    t2=torch.linspace(1,10,4)
    print(f't2:{t2},type:{type(t2)}')    #t2:tensor([ 1.,  4.,  7., 10.]),type:<class 'torch.Tensor'>
    print('-' * 30)

#2.定义函数，创建随机张量
def demo02():
    #torch.initial_seed()
    torch.manual_seed(3)                #设置随机种子

    #创建均匀分布（0,1）随机张量
    t1=torch.rand(size=(2,3))
    print(f't1:{t1},type:{type(t1)}')
    print('-'*30)

    t2=torch.randn(size=(2,3))
    print(f't2:{t2},type:{type(t2)}')

    t3=torch.randint(1,10,size=(3,5))
    print(f't1:{t3},type:{type(t3)}')
    print('-' * 30)


if __name__ == '__main__':
    demo01()
    demo02()
