import torch
import matplotlib.pyplot as plt

ELEMENT_NUMBER = 30

def dm01():
    torch.manual_seed(0)
    temperature = torch.randn(size=[ELEMENT_NUMBER,])*10
    print(temperature)

    days = torch.arange(1,ELEMENT_NUMBER +1,1)
    plt.plot(days,temperature,color='r')
    plt.scatter(days,temperature)
    plt.show()

def dm02(beta = 0.9):
    torch.manual_seed(0)
    temperature = torch.randn(size=[ELEMENT_NUMBER,])*10
    print(temperature)

    exp_weight_avg = []
    for idx,temp in enumerate(temperature,1):
        if idx == 1:
            exp_weight_avg.append(temp)
            continue
        new_expt =exp_weight_avg[idx-2] * beta + (1-beta) * temp
        exp_weight_avg.append(new_expt)

    days = torch.arange(1, ELEMENT_NUMBER + 1, 1)
    plt.plot(days, temperature, color='r')
    plt.scatter(days, temperature)
    plt.show()

if __name__ == '__main__':
    #dm01()
    #dm02(0.5)
    dm02(0.9)

