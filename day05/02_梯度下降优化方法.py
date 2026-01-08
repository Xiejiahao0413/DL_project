import torch
from torch import optim


def dm01_momentum():
    #1.初始化权重参数
    w = torch.tensor([1.0],requires_grad=True,dtype=torch.float32)
    #2.定义损失参数
    criterion  = ((w ** 2)/2.0)
    #3.创建优化器（函数对象）-——>基于SGD（随机梯度下降），加入参数momentum，
    #参数1：（待优化的）参数列表，         参2：学习率   参3：动量参数
    optimizer = optim.SGD(params=[w], lr=0.01, momentum=0.9)
    #4.计算梯度值：梯度清零+反向传播+参数更新
    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(f'w:{w},w.grad:{w.grad}')

    #5.重复上述的步骤，第2次 更新权重参数
    #5.1 定义损失函数
    criterion = ((w**2)/2.0)
    #5.2 计算梯度值：梯度清零+反向传播+参数更新
    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    #5.3 打印结果
    print(f'w:{w},w.grad:{w.grad}')

def dm02_adagrad():
    w = torch.tensor([1.0],requires_grad=True,dtype=torch.float32)
    criterion = ((w**2)/2.0)

    # 思路1：基于SGD（随机梯度下降），加入参数momentum，
    #optimizer = optim.SGD(params=[w], lr=0.01, momentum=0.9)

    #思路2：基于AdaGrad(自适应学习率)
    optimizer = optim.Adagrad(params=[w],lr=0.01)

    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(f'w:{w},w.grad:{w.grad}')

    criterion = ((w**2)/2.0)
    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(f'w:{w},w.grad:{w.grad}')

def dm03_rmsprop() -> object:
    w = torch.tensor([1.0],requires_grad=True,dtype=torch.float32)
    criterion = ((w**2)/2.0)

    # 思路1：基于SGD（随机梯度下降），加入参数momentum，
    #optimizer = optim.SGD(params=[w], lr=0.01, momentum=0.9)

    #思路2：基于AdaGrad(自适应学习率)
    #optimizer = optim.Adagrad(params=[w],lr=0.01)

    #思路3：基于RMSProp(自适应学习率)
    optimizer = optim.RMSprop(params=[w],lr=0.01)

    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(f'w:{w},w.grad:{w.grad}')

    criterion = ((w**2)/2.0)
    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(f'w:{w},w.grad:{w.grad}')

def dm04_Adam():
    w = torch.tensor([1.0], requires_grad=True, dtype=torch.float32)
    criterion = ((w ** 2) / 2.0)

    # 思路1：基于SGD（随机梯度下降），加入参数momentum，
    # optimizer = optim.SGD(params=[w], lr=0.01, momentum=0.9)

    # 思路2：基于AdaGrad(自适应学习率)
    # optimizer = optim.Adagrad(params=[w],lr=0.01)

    # 思路3：基于RMSProp(自适应学习率)
    optimizer = optim.RMSprop(params=[w], lr=0.01)

    #思路4：基于Adam(自适应矩估计)       beats=(梯度用的衰减系数，学习率用的衰减系数)
    optimizer = optim.Adam(params=[w],lr=0.01,betas=(0.9,0.999))

    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(f'w:{w},w.grad:{w.grad}')

    criterion = ((w ** 2) / 2.0)
    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(f'w:{w},w.grad:{w.grad}')

if __name__ == '__main__':
    #dm01_momentum()
    #dm02_adagrad()
    #dm03_rmsprop()
    dm04_Adam()