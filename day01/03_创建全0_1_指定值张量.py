import torch

#全1张量
t1 = torch.ones(2,3)
print(f't1:{t1},type:{type(t1)}')         #t1:tensor([[1., 1., 1.],[1., 1., 1.]]),type:<class 'torch.Tensor'>
print('-'*30)

#3行2列
t2 = torch.tensor([[1,2],[3,4],[5,6]])
print(f't2:{t2},type:{type(t2)}')         ##type:<class 'torch.Tensor'>
print('-'*30)

#
t3 = torch.ones_like(t2)
print(f't3:{t3},type:{type(t3)}')         #t3:tensor([[1, 1],[1, 1],[1, 1]]),type:<class 'torch.Tensor'>
print('-'*30)

#基于t2的形状，创建全0张量
t4 = torch.zeros_like(t2)
print(f't4:{t4},type:{type(t4)}')         #t4:tensor([[0, 0],[0, 0],[0, 0]]),type:<class 'torch.Tensor'>
print('-'*30)

#基于t2的形状，创建255张量
t5 = torch.full_like(t2,255)
print(f't5:{t5},type:{type(t5)}')         #t5:tensor([[255, 255],[255, 255],[255, 255]]),type:<class 'torch.Tensor'>
print('-'*30)

