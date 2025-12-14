import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

# 加载数据集
iris = load_iris()
# 选择两类：Setosa (0) vs Versicolor (1)
X = iris.data[:100, :3]  # 使用前三个特征：Sepal Length, Sepal Width, Petal Length
y = iris.target[:100]

# 训练 SVM 分类器
clf = SVC(kernel='linear')
clf.fit(X, y)

# 创建图形
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 生成网格
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
z_min, z_max = X[:, 2].min() - 1, X[:, 2].max() + 1

xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                     np.arange(y_min, y_max, 0.1))

# 计算决策函数的值，用于绘制决策平面
Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel(), np.zeros_like(xx.ravel()) + X[:, 2].mean()])
Z = Z.reshape(xx.shape)

# 绘制决策平面，使用渐变色
ax.plot_surface(xx, yy, Z, alpha=0.5, cmap=cm.coolwarm, linewidth=0, antialiased=True)

# 绘制数据点
scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap=cm.coolwarm, edgecolor='k', s=100, marker='o', alpha=1)

# 额外调整图形视觉效果
ax.set_xlabel('Sepal Length', fontsize=14)
ax.set_ylabel('Sepal Width', fontsize=14)
ax.set_zlabel('Petal Length', fontsize=14)
ax.set_title('3D Decision Boundary (SVM, 2 Classes, 3 Features)', fontsize=16)

# 增加一个颜色条，显示分类
cbar = fig.colorbar(scatter, ax=ax, shrink=0.5, aspect=10)
cbar.set_label('Class', rotation=270, labelpad=20)

# 设置合适的视角
ax.view_init(elev=30, azim=45)

# 显示图形
plt.show()
