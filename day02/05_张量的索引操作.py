import torch

torch.manual_seed(24)

t1=torch.randint(1,10,(5,5))
print(f't1:{t1}')
print('-'*30)


print(t1[1])       #tensor([7, 8, 5, 8, 4])
print(t1[1,:])     #同上
print('-'*30)


print(t1[:,2])
print('-'*30)     #tensor([9, 5, 3, 4, 5])


print(t1[[0,1],[1,2]])   #tensor([9, 5])
print(t1[[1,1],[1,3]])   #tensor([8, 8])

print(t1[[[0],[1]],[1,2]])
print('-'*30)


print(t1[:3,:2])

print(t1[1:,:2])

print(t1[1::2,::2])
print('-'*30)


print(t1[:,2]>5)            #tensor([ True, False, False, False, False])
print('-'*30)


'''
[
    [
        [3, 4, 6, 5],
        [8, 8, 8, 3],
        [4, 9, 6, 7]
    ],
    [
        [2, 8, 8, 5],
        [6, 4, 2, 2],
        [2, 7, 9, 4]
    ]
]
'''
t2=torch.randint(1,10,(2,3,4))
print(f't2:{t2}')

print(t2[0,:,:1])

print(t2[:,0,:])

print(t2[:,:,0])













