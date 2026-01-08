import torch

t1 = torch.tensor([[1,2,3],[4,5,6]],dtype=torch.float)  #默认float32
print(f't1:{t1}')


print(t1.sum(dim=0))
print(t1.sum(dim=1))
print(t1.sum())
print('-'*30)
'''
tensor([5., 7., 9.])
tensor([ 6., 15.])
tensor(21.)
'''


print(t1.max(dim=0))
print(t1.max(dim=1))
print(t1.max())
print('-'*30)
'''
torch.return_types.max(
values=tensor([4., 5., 6.]),
indices=tensor([1, 1, 1]))
torch.return_types.max(
values=tensor([3., 6.]),
indices=tensor([2, 2]))
tensor(6.)'''


print(t1.mean(dim=0))
print(t1.mean(dim=1))
print(t1.mean())
print('-'*30)
'''
tensor([2.5000, 3.5000, 4.5000])
tensor([2., 5.])
tensor(3.5000)'''

