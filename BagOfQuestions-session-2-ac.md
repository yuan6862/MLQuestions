## Question: Decision Boundary

A logistic regression classifier with two features uses

$$
\hat{y}=\sigma(w_1x_1+w_2x_2+b)
$$

and predicts class 1 when $\hat{y}>0.5$.

1. Explain why $\hat{y}>0.5$ is equivalent to $w_1x_1+w_2x_2+b>0$.
2. Write the decision boundary equation, then rewrite it as $x_2=ax_1+c$ assuming $w_2 \neq 0$.
3. Explain what is special about the decision boundary of logistic regression with two input features.
4. Does applying the nonlinear sigmoid make the decision boundary nonlinear? Explain.

## Question: Numerical Boundary

For the model

$$
\hat{y}=\sigma(2x_1-x_2-1),
$$

use threshold 0.5.

1. Write the decision boundary equation and convert it into the form $x_2=ax_1+c$.
2. Classify the point $(x_1,x_2)=(2,1)$.
3. Classify the point $(x_1,x_2)=(0,0)$.

---

## 中文翻译

## 题目一：决策边界

一个二特征的逻辑回归分类器使用

$$
\hat{y}=\sigma(w_1x_1+w_2x_2+b)
$$

当 $\hat{y}>0.5$ 时预测为类别 1。

1. 解释为什么 $\hat{y}>0.5$ 等价于 $w_1x_1+w_2x_2+b>0$。
2. 写出决策边界方程，然后在 $w_2 \neq 0$ 的假设下，将其改写为 $x_2=ax_1+c$ 的形式。
3. 解释二输入特征的逻辑回归决策边界有何特殊性。
4. 应用非线性的 sigmoid 函数是否使决策边界变为非线性？请解释。

## 题目二：数值边界

对于模型

$$
\hat{y}=\sigma(2x_1-x_2-1),
$$

使用阈值 0.5。

1. 写出决策边界方程，并将其转化为 $x_2=ax_1+c$ 的形式。
2. 对点 $(x_1,x_2)=(2,1)$ 进行分类。
3. 对点 $(x_1,x_2)=(0,0)$ 进行分类。

---

## 标准解答

### 题目一解答

#### 第1题：$\hat{y}>0.5$ 等价于 $z>0$ 的证明

sigmoid 函数的定义为：

$$\sigma(z) = \frac{1}{1+e^{-z}}$$

**关键性质：** sigmoid 是严格单调递增函数，且 $\sigma(0) = 0.5$。

推导过程：

$$\hat{y} > 0.5$$
$$\sigma(z) > \sigma(0)$$

由于 $\sigma$ 严格单调递增，上式等价于：

$$z > 0$$

即：

$$w_1x_1 + w_2x_2 + b > 0$$

反之，当 $z < 0$ 时 $\sigma(z) < 0.5$，预测为类别 0。**决策边界恰好就是 $z = 0$ 的点集。**

---

#### 第2题：决策边界方程及斜截式

**决策边界方程（令 $z = 0$）：**

$$w_1x_1 + w_2x_2 + b = 0$$

**改写为 $x_2 = ax_1 + c$ 的形式（$w_2 \neq 0$）：**

$$w_2 x_2 = -w_1 x_1 - b$$

$$\boxed{x_2 = -\frac{w_1}{w_2} x_1 - \frac{b}{w_2}}$$

其中斜率 $a = -\dfrac{w_1}{w_2}$，截距 $c = -\dfrac{b}{w_2}$。

---

#### 第3题：决策边界的特殊性

逻辑回归（两个输入特征）的决策边界是**一条直线**，这具有以下特殊性质：

1. **线性性**：边界是特征空间中的一条直线（更一般地，$d$ 维特征空间中是一个 $(d-1)$ 维超平面）。
2. **由参数唯一确定**：整条边界完全由权重 $w_1, w_2$ 和偏置 $b$ 确定，模型只需学习这三个参数。
3. **几何意义**：权重向量 $[w_1, w_2]^T$ 垂直于决策边界直线，$b$ 控制直线的位移。
4. **局限性**：仅能解决**线性可分**问题，对于环形、螺旋形等非线性可分数据，单层逻辑回归无法正确分类。

---

#### 第4题：sigmoid 是否使决策边界非线性？

**不会。** 应用非线性 sigmoid 并不会使决策边界变为非线性。

**原因分析：**

决策边界定义为 $\hat{y} = 0.5$，即 $\sigma(z) = 0.5$，即 $z = 0$。

$$z = w_1 x_1 + w_2 x_2 + b = 0$$

这个方程本身是关于 $x_1, x_2$ 的**线性方程**，描述的是一条直线。sigmoid 只是将线性得分 $z$ 映射到概率区间 $(0, 1)$，它**作用于 $z$ 这个标量**，而不是直接对 $x_1, x_2$ 进行非线性变换。

因此，非线性来自 sigmoid 的**输出空间**（概率映射），而不是**决策边界的形状**。决策边界始终是线性的。

---

### 题目二解答

模型：$\hat{y}=\sigma(2x_1-x_2-1)$，即 $w_1=2, w_2=-1, b=-1$

#### 第1题：决策边界方程

令 $z = 0$：

$$2x_1 - x_2 - 1 = 0$$

改写为 $x_2 = ax_1 + c$：

$$x_2 = 2x_1 - 1$$

斜率 $a = 2$，截距 $c = -1$。

---

#### 第2题：分类点 $(2, 1)$

计算线性得分：

$$z = 2(2) - 1 - 1 = 4 - 1 - 1 = 2$$

由于 $z = 2 > 0$，所以 $\hat{y} = \sigma(2) > 0.5$。

$$\boxed{\text{预测类别：1}}$$

---

#### 第3题：分类点 $(0, 0)$

计算线性得分：

$$z = 2(0) - 0 - 1 = -1$$

由于 $z = -1 < 0$，所以 $\hat{y} = \sigma(-1) < 0.5$。

$$\boxed{\text{预测类别：0}}$$
