import torch

def demo01():
    t1 = torch.tensor([[1,2,3],[4,5,6]])
    print(f't1:{t1}')

    t2 = torch.tensor([[1,2,3], [4,5,6]])
    print(f't2:{t2}')

    #t3 = t1*t2
    t3 = t1.mul(t2)                       #t3:tensor([[ 1,  4,  9],[16, 25, 36]])
    print(f't3:{t3}')                     #同上
    print('-'*30)


def demo02():
    t1 = torch.tensor([[1, 2, 3], [4, 5, 6]])
    print(f't1:{t1}')

    t2 = torch.tensor([[1, 2,], [3, 4], [5, 6]])
    print(f't2:{t2}')

    t3 = t1@t2
    print(f't3:{t3}')                    #t3:tensor([[ 1,  4,  9],[16, 25, 36]])

    t4 = torch.tensor([1, 2, 3])
    t5 = torch.tensor([4, 5, 6])
    t6 = t4.dot(t5)
    print(f't6:{t6}')                    #t6:32


def demo03():
    pass



if __name__ == '__main__':
    demo01()
    demo02()
    demo03()