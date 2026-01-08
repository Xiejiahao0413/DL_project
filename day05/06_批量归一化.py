import torch
import torch.nn as nn
from torch.nn import Linear


def dm01():
    #1.创建图像样本数据
    #1张照片，2个通道，3行4列（像素点）
    input_2d = torch.randn(size=(1,2,3,4))
    print(f'input_2d:{input_2d}')

    #2.创建批量归一化（BN层）
    #参1：输入特征数 = 图片的通道数
    #参2：噪声数（小常数），默认为1e-5
    #参3：动量数，用于计算移动平局统计量的动量数
    #参4：表示使用可学习的变换参数（入，beita）对标准化后的数据进行缩放和平移
    bn2d = nn.BatchNorm2d(num_features=2,eps=1e-5,momentum=0.1,affine=True)

    output_2d = bn2d(input_2d)
    print(f'output_2d:{output_2d}')

def dm02():
    input_1d = torch.randn(size=(2,2))
    print(f'input_1d:{input_1d}')

    linear1 = nn.Linear(2,4)

    l1 = linear1(input_1d)
    print(f'l1:{l1}')

    bn1d = nn.BatchNorm1d(num_features=4)
    output_1d = bn1d(l1)
    print(f'output_1d:{output_1d}')



if __name__ == '__main__':
    #dm01()
    dm02()