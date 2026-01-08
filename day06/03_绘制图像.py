import numpy as np
import matplotlib.pyplot as plt
import torch

#定义函数，绘制全黑，全白图
def dm01():
    #1. 定义全黑图片
    img1 = np.zeros((200,200,3))
    #print(f'img1:{img1}')

    #2. 绘制图片
    plt.imshow(img1)
    plt.axis('off')
    plt.show()

    img2 = torch.full(size=(200,200,3),fill_value=255)
    plt.imshow(img2)
    plt.axis('off')
    plt.show()

def dm02():
    img1 = plt.imread('./data/img.jpg')
    # print(f'img1:{img1}')
    # # HWC：高度，宽度，通道
    # print(f'img1.shape:{img1.shape}')       #img1.shape:(640, 640, 3)

    plt.imsave('./data/img_copy.jpg',img1)

    plt.imshow(img1)
    plt.show()

if __name__ == '__main__':
    #dm01()
    dm02()