import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.patches as mpatches

# ============================================
# 数据准备
# ============================================
iris = load_iris()
X = iris.data[:100, :3]  # 前两类，三个特征
y = iris.target[:100]

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# 训练模型
model = LogisticRegression(max_iter=200, random_state=42)
model.fit(X_train, y_train)

# ============================================
# 创建网格
# ============================================
grid_size = 25
x_range = np.linspace(-3, 3, grid_size)
y_range = np.linspace(-3, 3, grid_size)
z_range = np.linspace(-3, 3, grid_size)

xx, yy, zz = np.meshgrid(x_range, y_range, z_range)
grid_points = np.c_[xx.ravel(), yy.ravel(), zz.ravel()]

# 预测概率和类别
probabilities = model.predict_proba(grid_points)[:, 1]
predictions = model.predict(grid_points)
prob_grid = probabilities.reshape(xx.shape)
pred_grid = predictions.reshape(xx.shape)

# ============================================
# 创建综合可视化
# ============================================
fig = plt.figure(figsize=(18, 14))
ax = fig.add_subplot(111, projection='3d')

# 设置深色背景
fig.patch.set_facecolor('#0a0a1a')
ax.set_facecolor('#0a0a1a')

# ============================================
# 1. 绘制3D决策边界（半透明体积）
# ============================================
print("Plotting 3D decision boundary...")

# 找到决策边界附近的点 (p≈0.5)
boundary_mask = np.abs(probabilities - 0.5) < 0.1
if np.any(boundary_mask):
    boundary_points = grid_points[boundary_mask]
    
    # 使用alpha形状创建边界表面（简化版）
    ax.scatter(boundary_points[:, 0], boundary_points[:, 1], boundary_points[:, 2],
              c='white', s=15, alpha=0.2, edgecolors='none', marker='.',
              label='Decision Boundary Region')

# ============================================
# 2. 绘制3D概率云（分层透明度）
# ============================================
print("Plotting 3D probability cloud...")

# 创建概率云 - 不同概率区域使用不同透明度
prob_regions = [
    (0.0, 0.3, 0.1, 'blue'),      # 低概率区域
    (0.3, 0.7, 0.15, 'purple'),   # 中等概率区域
    (0.7, 1.0, 0.1, 'red')        # 高概率区域
]

for prob_min, prob_max, alpha, color_name in prob_regions:
    region_mask = (probabilities >= prob_min) & (probabilities <= prob_max)
    if np.any(region_mask):
        region_points = grid_points[region_mask]
        region_probs = probabilities[region_mask]
        
        # 根据概率值着色
        colors = plt.cm.RdYlBu(region_probs)
        colors[:, 3] = alpha  # 设置透明度
        
        ax.scatter(region_points[:, 0], region_points[:, 1], region_points[:, 2],
                  c=colors, s=10, edgecolors='none', marker='.', alpha=alpha)

# ============================================
# 3. 绘制决策表面（在关键平面上）
# ============================================
print("Plotting decision surfaces...")

# 在三个坐标平面上绘制决策表面
planes = [
    ('XY', 0, 'Sepal Length', 'Sepal Width'),
    ('XZ', 1, 'Sepal Length', 'Petal Length'),
    ('YZ', 2, 'Sepal Width', 'Petal Length')
]

for plane_name, axis_value, xlabel, ylabel in planes:
    # 创建平面网格
    if plane_name == 'XY':
        X_plane, Y_plane = np.meshgrid(x_range, y_range)
        Z_plane = np.ones_like(X_plane) * axis_value
        plane_points = np.c_[X_plane.ravel(), Y_plane.ravel(), Z_plane.ravel()]
    elif plane_name == 'XZ':
        X_plane, Z_plane = np.meshgrid(x_range, z_range)
        Y_plane = np.ones_like(X_plane) * axis_value
        plane_points = np.c_[X_plane.ravel(), Y_plane.ravel(), Z_plane.ravel()]
    else:  # YZ
        Y_plane, Z_plane = np.meshgrid(y_range, z_range)
        X_plane = np.ones_like(Y_plane) * axis_value
        plane_points = np.c_[X_plane.ravel(), Y_plane.ravel(), Z_plane.ravel()]
    
    # 预测该平面的概率
    plane_probs = model.predict_proba(plane_points)[:, 1].reshape(X_plane.shape)
    
    # 绘制半透明表面
    surf = ax.plot_surface(X_plane, Y_plane, Z_plane,
                          facecolors=plt.cm.RdYlBu(plane_probs),
                          rstride=2, cstride=2,
                          alpha=0.3,
                          linewidth=0.5,
                          edgecolor='white',
                          antialiased=True)

# ============================================
# 4. 绘制数据点和分类结果
# ============================================
print("Plotting data points with predictions...")

# 预测所有训练数据的概率
train_probs = model.predict_proba(X_scaled)[:, 1]

# 根据预测正确性着色
predictions_all = model.predict(X_scaled)
correct = predictions_all == y

# 正确分类的点
if np.any(correct):
    ax.scatter(X_scaled[correct, 0], X_scaled[correct, 1], X_scaled[correct, 2],
              c='#00FF00', s=100, edgecolors='white', linewidth=2,
              alpha=0.9, marker='o', label='Correctly Classified')

# 错误分类的点
if np.any(~correct):
    ax.scatter(X_scaled[~correct, 0], X_scaled[~correct, 1], X_scaled[~correct, 2],
              c='#FF0000', s=150, edgecolors='white', linewidth=2,
              alpha=0.9, marker='X', label='Misclassified')

# ============================================
# 5. 绘制概率梯度流线
# ============================================
print("Plotting probability gradient streamlines...")

# 采样点
skip = 4
x_samples = xx[::skip, ::skip, ::skip].ravel()
y_samples = yy[::skip, ::skip, ::skip].ravel()
z_samples = zz[::skip, ::skip, ::skip].ravel()

sample_points = np.c_[x_samples, y_samples, z_samples]
sample_probs = model.predict_proba(sample_points)[:, 1]

# 绘制梯度箭头
for i in range(0, len(sample_points), 5):
    prob = sample_probs[i]
    if 0.2 < prob < 0.8:  # 只在中概率区域绘制
        # 计算梯度方向（指向p=0.5）
        direction = 0.5 - prob
        length = 0.5 * abs(direction)
        
        if length > 0.05:
            ax.quiver(sample_points[i, 0], sample_points[i, 1], sample_points[i, 2],
                     direction * 0.6, direction * 0.4, direction * 0.2,
                     length=length, color=plt.cm.RdYlBu(prob), alpha=0.6,
                     arrow_length_ratio=0.3, linewidth=1.5)

# ============================================
# 6. 坐标轴和样式设置
# ============================================
ax.set_xlabel('Sepal Length (Normalized)', fontsize=12, color='white', labelpad=12)
ax.set_ylabel('Sepal Width (Normalized)', fontsize=12, color='white', labelpad=12)
ax.set_zlabel('Petal Length (Normalized)', fontsize=12, color='white', labelpad=12)

# 设置坐标轴样式
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
ax.xaxis.pane.set_edgecolor('#444444')
ax.yaxis.pane.set_edgecolor('#444444')
ax.zaxis.pane.set_edgecolor('#444444')

ax.grid(True, color='gray', alpha=0.2, linestyle='--')

# 设置视角
ax.view_init(elev=25, azim=135)

# ============================================
# 7. 添加统计信息和评估指标
# ============================================
# 计算各种评估指标
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# 主标题
fig.suptitle('Task 4: Advanced 3D Classification Visualization\nCombining Decision Boundary + Probability Map', 
             fontsize=18, fontweight='bold', color='white', y=0.96)

# 模型性能指标
metrics_text = (f'Model Performance:\n'
                f'Accuracy: {accuracy:.3f} | Precision: {precision:.3f}\n'
                f'Recall: {recall:.3f} | F1-Score: {f1:.3f}')
fig.text(0.5, 0.88, metrics_text, ha='center', fontsize=11, color='white',
         bbox=dict(boxstyle='round', facecolor='#1a1a2a', alpha=0.9, edgecolor='#555555'))

# 可视化说明
viz_info = ('Visualization Components:\n'
            '• White cloud: Decision boundary region (p≈0.5)\n'
            '• Colored volume: Probability distribution\n'
            '• Transparent planes: Probability on coordinate planes\n'
            '• Green/Red points: Correct/Misclassified samples\n'
            '• Arrows: Probability gradient direction')
fig.text(0.02, 0.02, viz_info, fontsize=9, color='white', linespacing=1.5,
         bbox=dict(boxstyle='round', facecolor='#1a1a2a', alpha=0.8, edgecolor='#555555'))

# ============================================
# 8. 添加颜色条和图例
# ============================================
# 颜色条
norm = Normalize(vmin=0, vmax=1)
sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlBu, norm=norm)
sm.set_array([])

cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.1)
cbar.set_label('Probability of Class 1', fontsize=11, color='white', labelpad=15)
cbar.ax.yaxis.set_tick_params(color='white')
cbar.ax.yaxis.label.set_color('white')
plt.setp(cbar.ax.get_yticklabels(), color='white')

# 图例
legend_elements = [
    mpatches.Patch(facecolor='#00FF00', edgecolor='white', label='Correct Classification'),
    mpatches.Patch(facecolor='#FF0000', edgecolor='white', label='Misclassification'),
    mpatches.Patch(facecolor='white', edgecolor='white', alpha=0.3, label='Decision Boundary'),
    mpatches.Patch(facecolor='#8888FF', edgecolor='white', alpha=0.2, label='Probability Cloud'),
]

ax.legend(handles=legend_elements, loc='upper left', fontsize=9,
          frameon=True, framealpha=0.9, facecolor='#1a1a2a', 
          edgecolor='white', labelcolor='white')

# ============================================
# 9. 调整布局和保存
# ============================================
plt.tight_layout(rect=[0, 0.04, 1, 0.96])

# 保存
plt.savefig('task4_advanced_combined.png', dpi=300, bbox_inches='tight',
            facecolor=fig.get_facecolor(), edgecolor='none')
print("Saved: task4_advanced_combined.png")
plt.show()