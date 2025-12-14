import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

# ============================================
# 自定义3D箭头
# ============================================
class Arrow3D(FancyArrowPatch):
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0,0), (0,0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return min(zs)

# ============================================
# 数据准备和模型训练
# ============================================
iris = load_iris()
X = iris.data[:100, :3]  # 使用前两个类别，三个特征
y = iris.target[:100]

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 训练逻辑回归模型
model = LogisticRegression(max_iter=200)
model.fit(X_scaled, y)

# 创建网格数据
x_range = np.linspace(-3, 3, 80)
y_range = np.linspace(-3, 3, 80)
z_range = np.linspace(-3, 3, 60)
X_grid, Y_grid, Z_grid = np.meshgrid(x_range, y_range, z_range)

# 为每个网格点计算概率
grid_points = np.c_[X_grid.ravel(), Y_grid.ravel(), Z_grid.ravel()]
probabilities = model.predict_proba(grid_points)[:, 1]
prob_3d = probabilities.reshape(X_grid.shape)

# 创建2D切片用于表面图
X_2d, Y_2d = np.meshgrid(x_range, y_range)
z_slice = 0  # 在z=0处切片
slice_points = np.c_[X_2d.ravel(), Y_2d.ravel(), np.ones_like(X_2d.ravel()) * z_slice]
prob_slice = model.predict_proba(slice_points)[:, 1].reshape(X_2d.shape)

# ============================================
# 创建高级3D可视化
# ============================================
fig = plt.figure(figsize=(18, 14))
ax = fig.add_subplot(111, projection='3d')

# 设置深色背景
fig.patch.set_facecolor('#0a0a1a')
ax.set_facecolor('#0a0a1a')

# ============================================
# 1. 绘制主要概率表面
# ============================================
# 创建自定义颜色映射
colors = ['#003366', '#0066CC', '#3399FF', '#66CCFF', '#99FFFF', 
          '#CCFFFF', '#FFFFFF', '#FFCCCC', '#FF9999', '#FF6666', '#FF3333', '#CC0000']
n_bins = 100
cmap_name = 'probability_cmap'
prob_cmap = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bins)

# 绘制主要概率表面 (p=0.5附近)
for prob_level in [0.3, 0.4, 0.5, 0.6, 0.7]:
    # 找到接近该概率的点
    mask = np.abs(prob_slice - prob_level) < 0.05
    if np.any(mask):
        # 为这些点创建高度
        Z_surface = np.sin(X_2d**2 + Y_2d**2) * prob_slice * 2
        
        # 绘制透明表面
        surf = ax.plot_surface(X_2d, Y_2d, Z_surface, 
                              facecolors=prob_cmap(prob_slice),
                              rstride=2, cstride=2, 
                              alpha=0.15 + 0.1 * (1 - abs(prob_level - 0.5)/0.5),
                              linewidth=0.5, 
                              edgecolor='white',
                              antialiased=True)

# ============================================
# 2. 绘制3D概率等值面切片
# ============================================
# 在多个Z平面上绘制
z_levels = [-2, -1, 0, 1, 2]
for z_level in z_levels:
    # 创建该平面的网格
    slice_points = np.c_[X_2d.ravel(), Y_2d.ravel(), np.ones_like(X_2d.ravel()) * z_level]
    slice_probs = model.predict_proba(slice_points)[:, 1].reshape(X_2d.shape)
    
    # 创建波浪形表面
    wave_factor = 0.3 * np.sin(0.5 * X_2d) * np.cos(0.5 * Y_2d)
    Z_wave = z_level + wave_factor * slice_probs
    
    # 绘制表面
    surf = ax.plot_surface(X_2d, Y_2d, Z_wave,
                          facecolors=prob_cmap(slice_probs),
                          rstride=3, cstride=3,
                          alpha=0.25,
                          linewidth=0.3,
                          edgecolor='#888888',
                          antialiased=True)

# ============================================
# 3. 绘制概率等高线
# ============================================
# 在多个高度绘制等高线
for height in [-1.5, 0, 1.5]:
    # 创建该高度的概率切片
    height_points = np.c_[X_2d.ravel(), Y_2d.ravel(), np.ones_like(X_2d.ravel()) * height]
    height_probs = model.predict_proba(height_points)[:, 1].reshape(X_2d.shape)
    
    # 绘制3D等高线
    contour = ax.contour(X_2d, Y_2d, height_probs, 
                        levels=[0.1, 0.3, 0.5, 0.7, 0.9],
                        colors=['#00FFFF', '#00CCFF', '#FFFFFF', '#FF9999', '#FF6666'],
                        linewidths=1.5,
                        linestyles=['--', '-.', '-', '-.', '--'],
                        offset=height,
                        alpha=0.6)

# ============================================
# 4. 绘制数据点
# ============================================
# Class 0: Setosa
class0 = y == 0
scatter0 = ax.scatter(X_scaled[class0, 0], X_scaled[class0, 1], X_scaled[class0, 2],
                     c='#00FFFF', s=150, edgecolors='white', linewidth=2,
                     alpha=0.9, marker='o', depthshade=False,
                     label='Class 0: Setosa')

# Class 1: Versicolor
class1 = y == 1
scatter1 = ax.scatter(X_scaled[class1, 0], X_scaled[class1, 1], X_scaled[class1, 2],
                     c='#FF6B6B', s=150, edgecolors='white', linewidth=2,
                     alpha=0.9, marker='^', depthshade=False,
                     label='Class 1: Versicolor')

# ============================================
# 5. 绘制概率流线和箭头
# ============================================
# 在关键点绘制梯度箭头
sample_points = np.array([
    [-2, -2, -2], [-2, 0, -2], [-2, 2, -2],
    [0, -2, -2], [0, 0, -2], [0, 2, -2],
    [2, -2, -2], [2, 0, -2], [2, 2, -2],
    [-2, -2, 0], [-2, 0, 0], [-2, 2, 0],
    [0, -2, 0], [0, 0, 0], [0, 2, 0],
    [2, -2, 0], [2, 0, 0], [2, 2, 0],
    [-2, -2, 2], [-2, 0, 2], [-2, 2, 2],
    [0, -2, 2], [0, 0, 2], [0, 2, 2],
    [2, -2, 2], [2, 0, 2], [2, 2, 2]
])

for point in sample_points:
    # 计算该点的概率
    prob = model.predict_proba([point])[0, 1]
    
    if 0.2 < prob < 0.8:  # 只在中概率区域绘制
        # 计算梯度方向（简化）
        grad_x = 0.5 - prob
        grad_y = 0.3 * (0.5 - prob)
        grad_z = 0.2 * (0.5 - prob)
        
        # 绘制3D箭头
        arrow = Arrow3D([point[0], point[0] + grad_x * 0.8],
                       [point[1], point[1] + grad_y * 0.8],
                       [point[2], point[2] + grad_z * 0.8],
                       mutation_scale=15, lw=2, arrowstyle='-|>', 
                       color=prob_cmap(prob), alpha=0.7)
        ax.add_artist(arrow)

# ============================================
# 6. 绘制决策边界网格
# ============================================
# 创建决策边界网格
theta = np.linspace(0, 2*np.pi, 30)
r = np.linspace(0, 3, 10)
Theta, R = np.meshgrid(theta, r)
X_boundary = R * np.cos(Theta)
Y_boundary = R * np.sin(Theta)

# 为每个边界点计算概率和高度
boundary_points = np.c_[X_boundary.ravel(), Y_boundary.ravel(), np.zeros_like(X_boundary.ravel())]
boundary_probs = model.predict_proba(boundary_points)[:, 1].reshape(X_boundary.shape)

# 创建波浪形决策边界
Z_boundary = 0.5 * np.sin(R * 2) * boundary_probs

# 绘制决策边界网格
wire = ax.plot_wireframe(X_boundary, Y_boundary, Z_boundary,
                        color='white', alpha=0.4, linewidth=1,
                        rstride=2, cstride=2)

# ============================================
# 7. 坐标轴和标签设置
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

# 设置网格
ax.grid(True, color='gray', alpha=0.2, linestyle='--')

# 设置视角
ax.view_init(elev=25, azim=45)

# ============================================
# 8. 添加标题、图例和颜色条
# ============================================
# 主标题
fig.suptitle('Advanced 3D Probability Landscape\nBinary Classification: Setosa vs Versicolor', 
             fontsize=18, fontweight='bold', color='white', y=0.95)

# 副标题
accuracy = model.score(X_scaled, y)
subtitle = f'Logistic Regression | Accuracy: {accuracy:.3f} | Features: 3D Probability Mapping'
fig.text(0.5, 0.88, subtitle, ha='center', fontsize=12, color='white',
         bbox=dict(boxstyle='round', facecolor='#1a1a2a', alpha=0.8, edgecolor='#555555'))

# 添加颜色条
norm = plt.Normalize(vmin=0, vmax=1)
sm = plt.cm.ScalarMappable(cmap=prob_cmap, norm=norm)
sm.set_array([])

cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.12)
cbar.set_label('Probability of Class 1', fontsize=12, color='white', labelpad=15)
cbar.ax.yaxis.set_tick_params(color='white')
cbar.ax.yaxis.label.set_color('white')
plt.setp(cbar.ax.get_yticklabels(), color='white')

# 添加图例
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#00FFFF', edgecolor='white', label='Class 0: Setosa'),
    Patch(facecolor='#FF6B6B', edgecolor='white', label='Class 1: Versicolor'),
    Patch(facecolor='white', edgecolor='white', alpha=0.3, label='Decision Boundary'),
    Patch(facecolor='#3399FF', edgecolor='white', alpha=0.2, label='Probability Surfaces'),
]

ax.legend(handles=legend_elements, loc='upper right', fontsize=10,
          frameon=True, framealpha=0.9, facecolor='#1a1a2a', 
          edgecolor='white', labelcolor='white')

# 调整布局
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# 保存图形
plt.savefig('task3_ultra_advanced_3d.png', dpi=300, bbox_inches='tight',
            facecolor=fig.get_facecolor(), edgecolor='none')
print("Saved: task3_ultra_advanced_3d.png")
plt.show()