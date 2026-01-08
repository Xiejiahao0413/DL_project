import torch
from torch._numpy import func


def dm01():
    x = torch.tensor([2.])
    iter_rec,loss_rec,x_rec = list(),list(),list()

    lr = 0.01

    max_iteration = 4
    for i in range(max_iteration):
        y = func(x)
        y.backward()
        print('Iter:{}')
