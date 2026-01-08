import torch.nn as nn
import matplotlib.pyplot as plt

def dm01():
    linear = nn.Linear(5,3)
    nn.init.uniform_(linear.weight)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm02():
    linear = nn.Linear(5,3)
    nn.init.constant_(linear.weight,3)
    nn.init.constant_(linear.bias,3)
    print(linear.weight.data)
    print(linear.bias.data)

def dm03():
    linear = nn.Linear(5,3)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm04():
    linear = nn.Linear(5,3)
    nn.init.ones_(linear.weight)
    nn.init.ones_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm05():
    linear = nn.Linear(5,3)
    nn.init.normal_(linear.weight)
    nn.init.normal_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm06():
    linear = nn.Linear(5,3)
    nn.init.kaiming_normal_(linear.weight)

    #nn.init.kaiming_uniform_(linear.weight)
    #nn.init.kaiming_normal_(linear.bias)
    print(linear.weight.data)
    #print(linear.bias.data)


def dm07():
    linear = nn.Linear(5,3)
    nn.init.xavier_uniform_(linear.weight)

    #nn.init.xavier_normal_(linear.weights)
    #nn.init.xavier_uniform_(linear.bias)
    print(linear.weight.data)
    #print(linear.bias.data)


if __name__ == '__main__':
    #dm01()
    #dm02()
    #dm03()
    #dm04()
    #dm05()
    #dm06()
    dm07()

