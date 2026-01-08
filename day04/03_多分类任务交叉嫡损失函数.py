import torch
import torch.nn as nn

def dm01():
    y_true = torch.tensor([[0,1,0],[1,0,0]],dtype=torch.float)
    y_pred = torch.tensor([1,2])
    criterion = nn.CrossEntropyLoss()
    loss = criterion(y_true,y_pred)
    print(f'损失值：{loss}')





if __name__ == '__main__':
    dm01()