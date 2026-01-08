import torch

torch.manual_seed(24)


#reshape()
def demo01():
    t1 = torch.randint(1,10,size=(2,3))
    print(f't1:{t1},shape:{t1.shape},row:{t1.shape[0]},columns:{t1.shape[1]},{t1.shape[-1]}')
    #t1:tensor([[5, 9, 9],[2, 7, 2]]),shape:torch.Size([2, 3]),row:2,columns:3,3


    t2=t1.reshape(1,6)
    print(f't2:{t2},shape:{t2.shape},row:{t2.shape[0]},columns:{t2.shape[1]},{t2.shape[-1]}')
    #t2:tensor([[6, 3, 4, 4, 7, 7]]),shape:torch.Size([1, 6]),row:1,columns:6,6

    # t3 = t1.reshape(2,5)
    # print(t3)                            #报错  数据大小不一
    print('-'*30)


#unsqueeze(),squeeze()
def demo02():
    t1 = torch.randint(1,10,size=(2,3))
    print(f't1:{t1},shape:{t1.shape}')  #t1:tensor([[8, 5, 8],[4, 7, 4]]),shape:torch.Size([2, 3])

    t2=t1.unsqueeze(0)
    print(f't2:{t2},shape:{t2.shape}')  #t2:tensor([[[8, 5, 8],[4, 7, 4]]]),shape:torch.Size([1, 2, 3])

    t3 = t1.unsqueeze(1)
    print(f't3:{t3},shape:{t3.shape}')  #3:tensor([[[8, 5, 8]],[[4, 7, 4]]]),shape:torch.Size([2, 1, 3])

    t4 = t1.unsqueeze(2)
    print(f't4:{t4},shape:{t4.shape}')

    #删除所有为1的维度
    t6 = torch.randint(1,10,size=(2,1,3,1,1))
    print(f't6:{t6},shape:{t6.shape}')    #Size([2, 1, 3, 1, 1]

    t7 = t6.squeeze()
    print(f't7:{t7},shape:{t7.shape}')     #Size([2, 3]
    print('-'*30)



#transpose(), permute()
def demo03():
    t1 = torch.randint(1,10,size=(2,3,4))
    print(f't1:{t1},shape:{t1.shape}')

    #改变维数（2,3,4）--->（3,2,4）
    t2=t1.transpose(0,1)
    print(f't1:{t1},shape:{t1.shape}')       #不改变原数据格式
    print(f't2:{t2},shape:{t2.shape}')       #Size([3, 2, 4]

    t3 = t1.transpose(0, -1)
    print(f't3:{t3},shape:{t3.shape}')       #Size([4, 3, 2]

    # 改变维数（2,3,4）--->（4,2,3）
    t4 = t1.permute(2,0,1)
    print(f't4:{t4},shape:{t4 .shape}')      #torch.Size([4, 2, 3]
    print('-'*30)


#view()只能修改连续的张量的形状，   连续张量=内存中存储顺序和在张量中显示的顺序相同
#contiguous()    把不连续的张量->连续的张量    基于张量中显示的顺序，修改内存中的存储顺序
def demo04():
    t1 = torch.randint(1,10,size=(2,3))
    print(f't1:{t1},shape:{t1.shape}')                                 #tensor([[4, 2, 2],[2, 7, 9]])
    #print(t1.is_contiguous())                #True

    t2 = t1.view(3,2)
    print(f't2:{t2},shape:{t2.shape}')
    print(t2.is_contiguous())                 #True

    t3 = t1.transpose(0,1)
    print(f't3:{t3},shape:{t3.shape}')
    print(t3.is_contiguous())                #Flase

    # t4 = t3.view(2,3)
    # print(f't4:{t4},shape:{t4.shape}')     #t3不连续，所以view（）无法改变其形状，报错

    t5 = t3.contiguous().view(2,3)
    print(f't5:{t5},shape:{t5.shape}')       #t5:tensor([[4, 2, 2],[7, 2, 9]]),shape:torch.Size([2, 3])
    print(t5.is_contiguous())                #True

if __name__ == '__main__':
    demo01()
    demo02()
    demo03()
    demo04()










