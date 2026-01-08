import numpy as np
import matplotlib.pyplot as plt

# 初始化参数
itermax = 20  # 最大迭代步数
Lam = [9, 5, 3, 1]  # 特征值
n = len(Lam)  # 矩阵维度
X = np.random.randn(n, n)  # 随机矩阵
A = X @ np.diag(Lam) @ np.linalg.inv(X)  # 构造以Lam为特征值的矩阵
x0 = np.ones((n, 1)) / np.sqrt(n)  # 迭代初始向量


# 1. 幂法 (Power Method)
x = x0.copy()
err_power = []
for _ in range(itermax):
    x = A @ x
    x = x / np.linalg.norm(x)  # 归一化近似特征向量
    lambda_approx = x.T @ A @ x  # 近似特征值
    err = np.abs(lambda_approx - 9)  # 与真实最大特征值9的误差
    err_power.append(err[0, 0])  # 存储误差


# 2. 移位幂法 (Shifted Power Method)
x = x0.copy()
sigma = 3.7  # 移位参数
B = A - sigma * np.eye(n)  # 移位后的矩阵
err_shifted = []
for _ in range(itermax):
    x = np.linalg.inv(B) @ x  # 移位幂法用B的逆（对应Rayleigh商修正）
    x = x / np.linalg.norm(x)  # 归一化近似特征向量
    lambda_approx = (x.T @ B @ x) + sigma  # 还原为原矩阵的特征值
    err = np.abs(lambda_approx - 9)  # 与真实最大特征值9的误差
    err_shifted.append(err[0, 0])  # 存储误差


# 3. 绘制误差图（对应图二）
plt.figure(figsize=(8, 6))
plt.semilogy(range(1, itermax+1), err_power, 'o-', label='Power Method', color='blue')
plt.semilogy(range(1, itermax+1), err_shifted, 'x-', label='Shifted PM', color='red')
plt.xlabel('Iteration')
plt.ylabel('Error (log scale)')
plt.title('Convergence of Power Method vs Shifted Power Method')
plt.legend()
plt.grid(alpha=0.3)
plt.show()