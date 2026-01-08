"""
add(),sub(),mul(),div(),neg()
add_(),sub_(),mul_(),div_(),neg_()     功能同上，只不过可以修改数据源

+ - * /  //                            同Python一样

"""

import torch
t1 = torch.tensor([1,2,3])

print(t1)                      #tensor([1, 2, 3])

t1.add_(10)
print(t1)                      #tensor([11, 12, 13])









