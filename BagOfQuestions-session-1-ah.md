## Question: Polynomial Regression as Feature Engineering

A dataset shows a curved relationship between one input $x$ and a target $y$, so a straight line underfits. Polynomial regression creates new input features from powers of $x$ but still learns linear parameters.

1. Write degree-2 and degree-3 polynomial regression models.
2. For degree $k$, write the general polynomial regression model and define the feature transformation $\phi(x)$.
3. Explain why polynomial regression becomes multiple linear regression after feature transformation.
4. Explain why the model can be nonlinear in $x$ but still linear in parameters.
5. Draw three curves on the same dataset: degree 1 underfitting, medium degree good fit, and very high degree overfitting.

---

## 中文翻译

### 问题：作为特征工程的多项式回归

数据集显示输入 $x$ 与目标 $y$ 之间存在曲线关系，因此直线拟合不足（欠拟合）。多项式回归通过从 $x$ 的幂次创建新的输入特征，但仍然学习线性参数。

1. 写出二阶和三阶多项式回归模型。
2. 对于 $k$ 阶多项式，写出通用多项式回归模型并定义特征变换 $\phi(x)$。
3. 解释为什么多项式回归在特征变换之后变成了多元线性回归。
4. 解释为什么模型可以关于 $x$ 是非线性的，但关于参数仍然是线性的。
5. 在同一数据集上画出三条曲线：一阶（欠拟合）、适中阶数（良好拟合）、非常高阶数（过拟合）。

---

## 标准解答

### 第1题：二阶和三阶多项式回归模型

**二阶（degree-2）多项式回归模型：**

$$
\hat{y} = w_0 + w_1 x + w_2 x^2
$$

该模型有 3 个参数：截距 $w_0$（等同于偏置 $b$）、一次项系数 $w_1$、二次项系数 $w_2$。它能拟合开口向上或向下的抛物线形状。

**三阶（degree-3）多项式回归模型：**

$$
\hat{y} = w_0 + w_1 x + w_2 x^2 + w_3 x^3
$$

该模型有 4 个参数，能拟合带有一个拐点的 S 形或 N 形曲线。

### 第2题：$k$ 阶通用模型与特征变换 $\phi(x)$

**通用 $k$ 阶多项式回归模型：**

$$
\hat{y} = w_0 + w_1 x + w_2 x^2 + \cdots + w_k x^k = \sum_{j=0}^{k} w_j x^j
$$

**特征变换 $\phi(x)$：**

定义特征映射将标量 $x$ 变换为 $(k+1)$ 维特征向量：

$$
\phi(x) = \begin{bmatrix} 1 \\ x \\ x^2 \\ \vdots \\ x^k \end{bmatrix} \in \mathbb{R}^{k+1}
$$

其中第一个分量 $1$ 对应截距项（偏置）。定义权重向量 $\mathbf{w} = [w_0, w_1, \ldots, w_k]^\top$，则模型可以写成内积形式：

$$
\hat{y} = \mathbf{w}^\top \phi(x) = \phi(x)^\top \mathbf{w}
$$

对于 $n$ 个样本，构造特征矩阵（Vandermonde 矩阵）：

$$
\Phi = \begin{bmatrix} \phi(x_1)^\top \\ \phi(x_2)^\top \\ \vdots \\ \phi(x_n)^\top \end{bmatrix} = \begin{bmatrix} 1 & x_1 & x_1^2 & \cdots & x_1^k \\ 1 & x_2 & x_2^2 & \cdots & x_2^k \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 1 & x_n & x_n^2 & \cdots & x_n^k \end{bmatrix} \in \mathbb{R}^{n \times (k+1)}
$$

批量预测为 $\hat{Y} = \Phi \mathbf{w}$。

### 第3题：为什么多项式回归在特征变换后变成多元线性回归

核心思想是：**多项式回归是对原始特征空间的非线性变换，但在变换后的特征空间中，它就是普通的线性回归**。

具体来说：

- 原始输入是一维标量 $x$。
- 经过特征变换 $\phi$，每个样本变成一个 $(k+1)$ 维特征向量 $\phi(x) = [1, x, x^2, \ldots, x^k]^\top$。
- 在新的特征空间中，每个"特征"分别是 $1, x, x^2, \ldots, x^k$，共 $(k+1)$ 个。
- 模型 $\hat{y} = \mathbf{w}^\top \phi(x)$ 是关于这 $(k+1)$ 个新特征的**加权线性组合**。

因此，如果我们把 $z_j = x^j$（$j = 0, 1, \ldots, k$）视为独立的输入特征，则 $\hat{y} = \sum_{j=0}^{k} w_j z_j$ 就是对 $z_0, z_1, \ldots, z_k$ 的多元线性回归，可以直接用标准线性回归的求解算法（梯度下降或正规方程）来拟合参数 $\mathbf{w}$。

### 第4题：为什么模型关于 $x$ 非线性但关于参数线性

**关于 $x$ 非线性**：模型输出 $\hat{y} = w_0 + w_1 x + w_2 x^2 + \cdots + w_k x^k$ 中含有 $x^2, x^3, \ldots$ 等高次项，当 $k \geq 2$ 时，$\hat{y}$ 关于 $x$ 是非线性的（即 $x$ 翻倍时 $\hat{y}$ 不等比例缩放）。

**关于参数线性**：尽管如此，给定 $x$，$x^2, \ldots, x^k$ 都是已知的常数（固定值），模型输出 $\hat{y}$ 是参数 $w_0, w_1, \ldots, w_k$ 的**线性函数**：即每个参数只以一次幂出现，且参数之间没有相乘项。这一性质使得损失函数（MSE）关于参数是凸的，从而：
- 梯度可以解析推导，形式简单；
- 优化问题存在全局最优解；
- 可以用线性代数工具（如正规方程 $\mathbf{w} = (\Phi^\top \Phi)^{-1} \Phi^\top \mathbf{y}$）直接求解。

**总结**：多项式回归体现了一个重要原则——通过对输入特征做非线性变换，可以大幅扩展模型的表达能力，同时保留线性模型在参数优化方面的良好性质。

### 第5题：欠拟合、良好拟合与过拟合的示意图

以下是三条曲线在同一散点数据集上的示意描述（假设真实关系是一条缓和的弧线）：

```
y
|          * *
|        *     *
|       *         *
|      *             *
|    *                 *
|   *                     *
+-------------------------------- x

曲线说明：
─────  degree-1（直线，欠拟合）：一条直线，无法捕捉数据的弯曲趋势，
       系统性地偏离所有数据点，训练误差和测试误差都较高（高偏差）。

─ ─ ─  中等阶数（良好拟合，如 degree 3~5）：曲线平滑地穿过数据的
       整体趋势，训练误差和测试误差都较低，泛化能力强。

·····  非常高阶数（过拟合，如 degree 15+）：曲线穿过每一个训练数据点，
       产生剧烈振荡，训练误差接近 0，但测试误差极高（高方差），
       对新数据的泛化能力极差。
```

**三种情况的对比总结：**

| 情况 | 模型阶数 | 偏差 | 方差 | 训练误差 | 测试误差 |
|------|---------|------|------|---------|---------|
| 欠拟合 | 过低（degree 1） | 高 | 低 | 高 | 高 |
| 良好拟合 | 适中 | 适中 | 适中 | 低 | 低 |
| 过拟合 | 过高（degree 15+） | 低 | 高 | 极低 | 高 |

选择合适的模型阶数（即模型复杂度）是机器学习中偏差-方差权衡（bias-variance tradeoff）的核心问题，通常通过交叉验证来确定最优阶数。
