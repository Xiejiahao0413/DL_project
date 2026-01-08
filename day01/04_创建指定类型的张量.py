import torch

#1.直接创建指定类型的张量
t1 = torch.tensor([1,2,3,4,5,],dtype=torch.float)
print(f't1:{t1},(元素)类型：{t1.dtype},(张量)类型：{type(t1)}')
#t1:tensor([1., 2., 3., 4., 5.]),(元素)类型：torch.float32,(张量)类型：<class 'torch.Tensor'>
print('-'*30)

#2.创建好张量后->做类型转换
t2 = t1.type(torch.int16)
print(f't2:{t2},(元素)类型：{t2.dtype},(张量)类型：{type(t2)}')
#t2:tensor([1, 2, 3, 4, 5], dtype=torch.int16),(元素)类型：torch.int16,(张量)类型：<class 'torch.Tensor'>
print('-'*30)

#3.type（）函数，推荐掌握
print(t2.half())
print(t2.float())
print(t2.double())
print(t2.short())
print(t2.int())

'''
tensor([1., 2., 3., 4., 5.], dtype=torch.float16)
tensor([1., 2., 3., 4., 5.])
tensor([1., 2., 3., 4., 5.], dtype=torch.float64)
tensor([1, 2, 3, 4, 5], dtype=torch.int16)
tensor([1, 2, 3, 4, 5], dtype=torch.int32)
'''












