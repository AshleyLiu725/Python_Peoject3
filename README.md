# Iris 分类与可视化实验 README

本项目基于 **Iris 数据集**，围绕分类模型的**决策边界**与**概率分布**展开，逐步从二维到三维、从基础到高级，完成了四个可视化任务。每个任务对应一个独立的 Python 脚本，展示不同层次的分类理解与可视化能力。

---

## 运行环境

* Python 3.8+
* 依赖库：

  ```bash
  numpy
  matplotlib
  scikit-learn
  ```

建议使用 Anaconda 或 venv 虚拟环境运行。

---

## 数据集说明

* 使用 `sklearn.datasets.load_iris()` 加载 Iris 数据集
* 类别：

  * Class 0：Setosa
  * Class 1：Versicolor
  * Class 2：Virginica
* 特征根据任务不同，选取 2 维或 3 维

---

## Task 1：二维分类概率与决策区域对比

**文件：** `task1_classifiers_2d.py`

### 内容说明

* 使用 **Petal Length + Petal Width** 两个特征
* 对比多种分类器：

  * Logistic Regression（不同正则强度）
  * Linear SVM
* 每个分类器一行，共四行
* 每行包含：

  1. Class 0 概率分布
  2. Class 1 概率分布
  3. Class 2 概率分布
  4. 最大概率对应的决策区域

### 可视化特点

* 渐变色概率热力图（contourf）
* 白色虚线概率等值线（0.25 / 0.5 / 0.75）
* 清晰的决策边界与训练 / 测试准确率标注

### 输出

* `task1_detailed_gradient.png`

---

## Task 2：三维 SVM 决策边界

**文件：** `task2_3d_boundary.py`

### 内容说明

* 二分类：Setosa vs Versicolor
* 使用 3 个特征：

  * Sepal Length
  * Sepal Width
  * Petal Length
* 训练线性 SVM

### 可视化特点

* 3D 散点图展示样本分布
* 使用 `decision_function` 绘制 3D 决策平面
* 渐变色表面 + 可旋转视角

### 目的

* 直观理解 **三维空间中的分类超平面**

---

## Task 3：高级三维概率场（Probability Landscape）

**文件：** `task3_3d_probability_map.py`

### 内容说明

* 二分类：Setosa vs Versicolor
* 模型：Logistic Regression（带标准化）
* 构建完整 3D 网格并计算类别概率

### 可视化组件

* 多层半透明 **概率表面**
* 不同 Z 切片的概率波动面
* 3D 概率等高线（contour）
* 概率梯度方向箭头（自定义 Arrow3D）
* 决策边界网格（wireframe）

### 风格特点

* 深色背景
* 高对比度配色
* 强调
