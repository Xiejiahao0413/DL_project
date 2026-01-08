import torch

t1 = torch.tensor([10,20],requires_grad=True,dtype = torch.float32)
print(f't1:{t1},type:{type(t1)}')

#3.通过detach()函数，拷贝一份张量，然后转换
t2 = t1.detach()
print(f't2:{t2},type:{type(t2)}')

#4.测试t1和t2是否共享同一块空间
t1.data[0]=100                         #叶子张量，若t1[0]=100直接修改原始创建的张量会导致RuntimeError
print(f't1:{t1},type:{type(t1)}')
print(f't2:{t2},type:{type(t2)}')      #结果显示t1和t2共享地址

#5.查看t1和t2谁可以自动微分
print(f't1:{t1.requires_grad}')        #True
print(f't2:{t2.requires_grad}')        #Flase
print('-'*30)

#6.把t2转换numpy对象
n1 = t2.numpy()
print(f't2:{t2},type:{type(t2)}')    #t2:tensor([100.,  20.]),type:<class 'torch.Tensor'>

#7.最终版
n2 = t1.detach().numpy()
print(f'n2:{n2},type:{type(n2)}')    #n2:[100.  20.],type:<class 'numpy.ndarray'>





