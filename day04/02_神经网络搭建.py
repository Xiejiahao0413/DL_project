import torch
import torch.nn as nn
from torchsummaryX import summary

#todo:1.搭建神经网络，即：自定义继承 nn.Module
class ModelDemo(nn.Module):
    #todo:1.1在init魔法方法中，完成初始化：父类成员，及 神经网络搭建
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3,3)
        self.linear2 = nn.Linear(3,2)
        self.output = nn.Linear(2,2)

        #隐藏层1进行参数初始化
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)

        # 隐藏层2进行参数初始化
        nn.init.kaiming_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    #todo:1.2 前向传播：输入层---隐藏层---输出层
    def forward(self,x):
        #隐藏层计算：加权求和+激活函数
        # x = self.linear1(x)
        # x = torch.sigmoid(x)

        x = torch.sigmoid(self.linear1(x))
        x = torch.relu(self.linear2(x))
        x = torch.softmax(self.output(x),dim=-1)   #dim=-1 按行计算

        #返回预测值
        return x


#todo:2. 模型训练
def train():
    my_model = ModelDemo()

    data = torch.randn(size=(5,3))
    print(f'data:{data}')
    print(f'data.shape:{data.shape}')
    print(f'data.requires_grad:{data.requires_grad}')      #False

    #调用神经网络模型--进行模型训练
    output = my_model(data)       #底层自动调用了forward()方法，进行前向传播
    print(f'output:{output}')
    print(f'output.shape:{output.shape}')
    print(f'output.requires_grad:{output.requires_grad}')
    print('-'*50)

    #查看和计算模型参数
    print('==========计算模型参数==========')
    #summary(my_model,data)
    #summary(my_model,input_size=(5,3))

    print('==========查看模型参数==========')

    for name, param in my_model.named_parameters():
        print(f'name:{name},param.shape:{param.shape}')



#todo:3.测试
if __name__ == '__main__':
    train()