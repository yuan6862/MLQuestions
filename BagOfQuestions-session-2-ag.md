## Question: TensorFlow Playground Feature Engineering for Curved and Ring-Shaped Boundaries

In a live TensorFlow Playground demo, we compare logistic regression behavior under different feature sets for binary classification with two raw inputs $(x_1, x_2)$. We focus on curved geometry such as center-vs-ring patterns, where class $y=0$ is concentrated near the origin and class $y=1$ forms an outer ring.

1. Starting from raw features only, write the logistic regression score $z$ and the decision boundary equation ($z=0$). Explain geometrically why this setup underfits the ring-vs-center pattern.
2. For univariate regression, write degree-2 and degree-3 polynomial models, then the general degree-$k$ form. Define a feature map $\phi(x)$ and explain why polynomial regression is still linear in parameters during optimization.
3. In TensorFlow Playground, enable engineered terms $x_1^2$ and $x_2^2$ so that $\phi(x) = [x_1, x_2, x_1^2, x_2^2]^T$. Write the transformed logistic score and boundary. State the qualitative sign pattern for weights/bias that would make $P(y=1\mid x)$ small near $(0,0)$ and larger in outer regions.
4. Suppose the class geometry changes from concentric circles to (i) axis-aligned ellipses and (ii) rotated ellipses. For each case, identify which engineered terms are required and explain when the cross term $x_1x_2$ becomes necessary.
5. Sketch three TensorFlow-Playground-style boundary outcomes on the original ring-vs-center dataset: (i) degree-1 underfitting, (ii) degree-2 good fit, and (iii) overly high-degree overfitting. Briefly interpret the bias-variance trade-off across the three sketches.

---

## 中文翻译

## 题目：TensorFlow Playground 的特征工程——曲线与环形边界

在 TensorFlow Playground 的现场演示中，我们比较逻辑回归在不同特征集下对二分类的行为，原始输入为 $(x_1, x_2)$。我们关注曲线几何形状，例如中心对环形的模式，其中类别 $y=0$ 集中在原点附近，类别 $y=1$ 形成外环。

1. 仅从原始特征出发，写出逻辑回归得分 $z$ 和决策边界方程（$z=0$）。从几何角度解释为什么此设置无法拟合环形-中心模式（欠拟合）。
2. 对于单变量回归，写出 2 次和 3 次多项式模型，以及一般的 $k$ 次形式。定义特征映射 $\phi(x)$ 并解释为什么多项式回归在优化时仍然是参数线性的。
3. 在 TensorFlow Playground 中，启用工程特征 $x_1^2$ 和 $x_2^2$，使 $\phi(x) = [x_1, x_2, x_1^2, x_2^2]^T$。写出变换后的逻辑回归得分和边界。说明权重/偏置的定性符号模式，使 $P(y=1\mid x)$ 在 $(0,0)$ 附近小，在外围区域较大。
4. 假设类别几何形状从同心圆变为 (i) 轴对齐椭圆和 (ii) 旋转椭圆。对每种情况，确定需要哪些工程特征，并解释何时需要交叉项 $x_1x_2$。
5. 在原始环形-中心数据集上，勾勒三种 TensorFlow Playground 风格的边界结果：(i) 1 次欠拟合，(ii) 2 次良好拟合，(iii) 过高次数过拟合。简要解释三种情况下的偏差-方差权衡。

---

## 标准解答

### 第1题：原始特征的逻辑回归与几何欠拟合

**逻辑回归得分（仅原始特征）：**

$$z = w_1 x_1 + w_2 x_2 + b$$

**决策边界方程（令 $z=0$）：**

$$w_1 x_1 + w_2 x_2 + b = 0$$

**几何解释——为什么欠拟合：**

这个方程在二维 $(x_1, x_2)$ 平面中是一条**直线**。

环形-中心模式（$y=0$ 在原点附近，$y=1$ 在外环）的真实决策边界是一个**圆**（或椭圆形曲线），大致形如 $x_1^2 + x_2^2 = r^2$。

任何直线都无法将圆形内部（$y=0$）与圆形外部（$y=1$）完全分开——无论直线如何旋转或平移，总有一半圆弧的类别会被错误分类。这是典型的**欠拟合（underfitting）**：模型容量（线性）不足以表达数据的真实结构（圆形边界）。

---

### 第2题：多项式回归的特征映射与参数线性性

**单变量二次多项式（degree-2）：**

$$\hat{y} = w_0 + w_1 x + w_2 x^2$$

**单变量三次多项式（degree-3）：**

$$\hat{y} = w_0 + w_1 x + w_2 x^2 + w_3 x^3$$

**一般 $k$ 次多项式：**

$$\hat{y} = \sum_{j=0}^{k} w_j x^j = w_0 + w_1 x + w_2 x^2 + \cdots + w_k x^k$$

**特征映射 $\phi(x)$：**

定义特征映射将原始输入 $x$ 变换为高维特征向量：

$$\phi(x) = \begin{bmatrix} 1 \\ x \\ x^2 \\ \vdots \\ x^k \end{bmatrix} \in \mathbb{R}^{k+1}$$

则模型可写为 $\hat{y} = w^T \phi(x)$，其中 $w = [w_0, w_1, \ldots, w_k]^T$。

**为什么在优化时仍是参数线性：**

尽管 $\phi(x)$ 对输入 $x$ 是非线性的，但模型 $\hat{y} = w^T \phi(x)$ 对**参数 $w$** 是线性的。在梯度下降优化时，我们对 $w$ 求梯度，而 $\phi(x)$ 是固定的（预先计算好的）特征值，不参与优化。因此，优化问题本质上仍是线性回归，只是在更高维的特征空间中进行，可以应用所有线性回归的解析工具（如最小二乘解）。

---

### 第3题：加入平方特征后的逻辑回归

**变换后的逻辑回归得分：**

$$z = w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_2^2 + b$$

**变换后的决策边界（令 $z=0$）：**

$$w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_2^2 + b = 0$$

这是一个**圆锥曲线方程**，可以表示圆、椭圆、抛物线或双曲线，具体取决于 $w_3, w_4, b$ 的值，能够拟合环形边界。

**权重符号模式（使 $P(y=1|x)$ 在原点附近小、在外围大）：**

目标：
- 在原点附近（$x_1 \approx 0, x_2 \approx 0$）：$z \ll 0 \Rightarrow P(y=1) \approx 0$
- 在外围（$x_1^2 + x_2^2 \gg 0$）：$z \gg 0 \Rightarrow P(y=1) \approx 1$

推导：
- 在原点，$x_1 = x_2 = x_1^2 = x_2^2 = 0$，所以 $z = b$，需要 $b < 0$（负偏置）
- 在外围，$x_1^2$ 和 $x_2^2$ 很大，需要 $w_3 > 0$ 和 $w_4 > 0$ 使 $z$ 变大

**定性符号模式：** $w_3 > 0$，$w_4 > 0$，$b < 0$（$w_1, w_2$ 可以接近 0 或为任意符号，取决于数据是否关于原点对称）。

---

### 第4题：轴对齐椭圆与旋转椭圆所需的特征

**(i) 轴对齐椭圆的边界：**

轴对齐椭圆方程为：

$$\frac{x_1^2}{a^2} + \frac{x_2^2}{b^2} = 1 \iff \alpha x_1^2 + \beta x_2^2 = 1$$

（其中 $\alpha = 1/a^2$，$\beta = 1/b^2$）

**所需特征：** $\{x_1^2, x_2^2\}$（以及偏置 $b$）就足够了。$\phi(x) = [x_1, x_2, x_1^2, x_2^2]^T$。

**不需要** $x_1 x_2$，因为椭圆的主轴与坐标轴对齐，无需耦合两个特征。

**(ii) 旋转椭圆的边界：**

旋转椭圆的一般方程为：

$$\alpha x_1^2 + \beta x_1 x_2 + \gamma x_2^2 + \delta x_1 + \epsilon x_2 + \zeta = 0$$

**所需特征：** $\{x_1, x_2, x_1^2, x_1 x_2, x_2^2\}$，必须加入交叉项 $x_1 x_2$。

**为什么 $x_1 x_2$ 是必要的：**

当椭圆相对坐标轴旋转了角度 $\theta$ 时，旋转变换 $(x_1', x_2') = R_\theta (x_1, x_2)$ 在椭圆方程展开后产生 $x_1 x_2$ 的交叉项，其系数 $\beta \propto \sin(2\theta) \neq 0$（当 $\theta \neq 0°$ 或 $90°$ 时）。没有 $x_1 x_2$ 项，模型只能表示轴对齐的二次曲线，无法捕捉旋转方向的耦合关系。

---

### 第5题：三种边界结果的偏差-方差权衡

**草图描述：**

```
(i) 1次 - 欠拟合          (ii) 2次 - 良好拟合         (iii) 高次 - 过拟合
┌──────────────┐          ┌──────────────┐           ┌──────────────┐
│  ○○○         │          │    ○○○       │           │  ╔══╗○○○     │
│○  /  ●●●    │          │  ╭─────╮     │           │ ║○○║●●╔═╗   │
│  /  ●  ●    │          │ ○│  ●● │●    │           │○║  ║ ●║●║   │
│ /  ●   ●    │          │  │ ●●● │     │           │ ╚══╝  ╚═╝   │
│/○  ○ ●  ●  │          │  ╰─────╯     │           │              │
└──────────────┘          └──────────────┘           └──────────────┘
直线无法分开圆与环          圆形/椭圆边界很好            边界弯曲过度
                           拟合数据形状               产生奇怪的"岛屿"
```

**偏差-方差权衡分析：**

| 场景 | 模型复杂度 | 偏差 | 方差 | 总误差 |
|------|----------|------|------|--------|
| (i) 1次欠拟合 | 低 | **高**（无法表达圆形边界） | 低 | 高（偏差主导）|
| (ii) 2次良好 | 中等 | 低（可表达圆/椭圆） | 中等 | **低**（最优权衡）|
| (iii) 高次过拟合 | 高 | 低 | **高**（对训练噪声过于敏感）| 高（方差主导）|

**解释：**

- **欠拟合（高偏差）：** 线性模型假设过于简单，无法捕捉圆形边界的本质形状，在训练集和测试集上都表现差。增大模型容量（加入 $x_1^2, x_2^2$）可以改善。

- **良好拟合：** 度-2 特征恰好匹配数据的真实结构（圆形或椭圆形边界），训练误差和泛化误差都低。

- **过拟合（高方差）：** 非常高次的多项式记住了训练数据中每个点的位置，边界变得极度弯曲和不规则。在训练集上近乎完美，但对新数据泛化极差。正则化（L1/L2）或减少特征数量可以缓解过拟合。
