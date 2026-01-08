"""
cat()      不改变维度数,拼接张量，除了拼接那个维度外，其他维度不改变维度
stack()    会改变维度数，拼接张量所有的维度都必须保持一致
"""

import torch

# torch.manual_seed(24)

t1 = torch.randint(1,10,(2,3))
print(f't1:{t1},shape:{t1.shape}')      #orch.Size([2, 3]

t2 = torch.randint(1,10,(2,3))
print(f't2:{t2},shape:{t2.shape}')      #orch.Size([2, 3]

t3 = torch.cat([t1,t2],dim=0)
print(f't3:{t3},shape:{t3.shape}')      #torch.Size([4, 3]

t4 = torch.cat([t1,t2],dim=1)
print(f't4:{t4},shape:{t4.shape}')      #shape:torch.Size([2, 6]

t5 = torch.cat([t1,t2],dim=-1)
print(f't5:{t5},shape:{t5.shape}')      #同上

print('-'*30)


torch.manual_seed(24)
#stack()    会改变维度数，拼接张量所有的维度都必须保持一致
t1 = torch.randint(1,10,(2,3))
print(f't1:{t1},shape:{t1.shape}')      #orch.Size([2, 3]

t2 = torch.randint(1,10,(2,3))
print(f't2:{t2},shape:{t2.shape}')      #orch.Size([2, 3]

t3 = torch.stack([t1,t2],dim=0)
print(f't3:{t3},shape:{t3.shape}')      #shape:torch.Size([2, 2, 3]
'''
[
    [
        [6, 9, 9],
        [2, 8, 7]
    ],
    [
        [8, 5, 8],
        [4, 7, 4]
    ]
]
'''

t4 = torch.stack([t1,t2],dim=1)
print(f't4:{t4},shape:{t4.shape}')      #shape:shape:torch.Size([2, 2, 3]
'''
[
    [
        [6, 9, 9],
        [8, 5, 8]
    ],
    [
        [2, 8, 7],
        [4, 7, 4]
    ]
]
'''

t5 = torch.stack([t1,t2],dim=2)
print(f't5:{t5},shape:{t5.shape}')      #shape:torch.Size([2, 3, 2]
'''
[
    [
        [6, 8],
        [9, 5],
        [9, 8]
    ],
    [   
        [2, 4],
        [8, 7],
        [7, 4]
    ]
]
'''

print('-'*30)














