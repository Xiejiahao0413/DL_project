import torch
import torch.nn as nn

#1. 创建循环网络层
# #参1：词向量的维度  参2,：隐藏状态向量维度 参3：隐藏层数量，默认是1
rnn = nn.RNN(input_size=128,hidden_size=256,num_layers=1)

#2. 定义变量，表示输入的x
#参1：每个句子的词的个数   参2：句子的数量    参3：词向量的维度
x = torch.randn(size=(5,32,128))

#3.定义变量，记录：上一时刻的隐藏状态
#参1：隐藏层的数量  参2：句子的数量  参3：隐藏状态向量维度
h0 = torch.randn(size=(1,32,256))

#4. 调用RNN处理，获取当前时刻的预测值 和 当前的隐藏状态git config --global user.name "Xiejiahao"
#参1：本次的输入   参2：上一次的隐藏状态

#返回值1：output：每个时间步的输出，包含 所有时间步的隐藏状态
#返回值2：h1:最后1个时间步的隐藏状态
output,h1 = rnn(x,h0)
print(f'output:{output.shape}')
print(f'h1:{h1.shape}')
