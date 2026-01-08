import torch
import torch.nn as nn
from torchsummaryX import summary


class ModelDemo(nn.Module):
    def __init__(self):
        super().__init__()

        # 使用nn.Sequential组织网络结构
        self.hidden_layers = nn.Sequential(
            nn.Linear(3, 3),
            nn.Sigmoid(),
            nn.Linear(3, 2),
            nn.ReLU(),
        )

        self.output = nn.Linear(2, 2)

        # 初始化参数
        self._init_weights()

    def _init_weights(self):
        """权重初始化方法"""
        # 隐藏层1（在Sequential中是第一个Linear）
        nn.init.xavier_normal_(self.hidden_layers[0].weight)
        nn.init.zeros_(self.hidden_layers[0].bias)

        # 隐藏层2（在Sequential中是第三个元素）
        nn.init.kaiming_normal_(self.hidden_layers[2].weight)
        nn.init.zeros_(self.hidden_layers[2].bias)

        # 输出层初始化
        nn.init.xavier_normal_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        x = self.hidden_layers(x)
        x = self.output(x)
        x = torch.softmax(x, dim=-1)
        return x


def train():
    my_model = ModelDemo()

    # 创建数据
    data = torch.randn(size=(5, 3))
    print(f'Input data shape: {data.shape}')
    print(f'Input data requires_grad: {data.requires_grad}')

    # 前向传播
    output = my_model(data)
    print(f'\nOutput shape: {output.shape}')
    print(f'Output requires_grad: {output.requires_grad}')
    print('-' * 50)

    # 验证输出（每行和为1，符合softmax特性）
    print('\n验证softmax输出（每行和应为1）:')
    row_sums = output.sum(dim=1)
    print(f'每行和: {row_sums}')

    # 使用summary查看模型 - 注意参数顺序
    print('\n========== 模型结构 ==========')

    # 方法1: 使用输入数据
    summary(my_model, data)

    # 方法2: 使用输入大小（batch_size需要单独指定）
    # summary(my_model, torch.zeros((5, 3)))  # 创建虚拟输入

    print('\n========== 模型参数详情 ==========')
    total_params = 0
    for name, param in my_model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        print(f'{name:25} | shape: {str(param.shape):15} | params: {param_count:6} | '
              f'trainable: {param.requires_grad}')

    print(f'\n总参数数量: {total_params:,}')


# 如果你想使用类似torchsummary的API，可以使用这个函数
def print_model_summary(model, input_shape):
    """打印模型摘要"""
    print(f"\n{'Layer (type)':<30} {'Output Shape':<20} {'Param #':<10}")
    print('=' * 70)

    # 模拟前向传播来获取各层输出形状
    x = torch.randn(input_shape)
    total_params = 0

    print(f"{'Input':<30} {str(x.shape):<20} {'0':<10}")

    # 手动遍历模型层
    for name, module in model.named_children():
        x = module(x)
        params = sum(p.numel() for p in module.parameters())
        total_params += params
        print(f"{name:<30} {str(x.shape):<20} {params:<10,}")

    print('=' * 70)
    print(f"{'Total params':<30} {'':<20} {total_params:<10,}")


# 额外的功能：计算模型大小
def calculate_model_size(model):
    """计算模型大小（MB）"""
    param_size = 0
    for param in model.parameters():
        param_size += param.numel() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.numel() * buffer.element_size()

    size_mb = (param_size + buffer_size) / 1024 ** 2
    return size_mb


if __name__ == '__main__':
    # 设置随机种子以确保可重复性
    torch.manual_seed(42)

    train()

    # 额外：计算模型大小
    model = ModelDemo()
    model_size = calculate_model_size(model)
    print(f'\n模型大小: {model_size:.2f} MB')

    # 使用自定义的summary函数
    print('\n========== 自定义模型摘要 ==========')
    print_model_summary(model, (5, 3))