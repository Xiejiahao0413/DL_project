import torch
import torch.nn as nn
from matplotlib import pyplot as plt

img = plt.imread('D:/pythonProject/DL_project/day06/data/img.jpg')
#print(f'img:{img},img.shape:{img.shape}')                                    #img.shape:(640, 640, 3)

img2 = torch.tensor(img,dtype=torch.float)
img2 = img2.permute(2,0,1)
# print(f'img2:{img2},img.shape:{img2.shape}')                              #img.shape:torch.Size([3, 640, 640])

img3 = img2.unsqueeze(dim = 0)
#print(f'img3:{img3},img3.shape:{img3.shape}')                              #torch.Size([1, 3, 640, 640])
 
#5. 创建卷积层对象，提取特征图
#参1：输入图像的特征数    参2：输出图像的通道数  参3：卷积核的大小  参4：步长   参5：填充
conv = nn.Conv2d(3,4,3,2,0)

#6. j具体的卷积计算
conv_img = conv(img3)

#8. 查看提取到的4个特征值
img4 = conv_img[0]

#9. CHW---HWC
img5 = img4.permute(1,2,0)

#10.可视化
feature1 = img5[:,:,2].detach().numpy()
plt.imshow(feature1)
plt.show()