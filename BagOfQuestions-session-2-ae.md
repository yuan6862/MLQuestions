## Question: One Gradient Descent Step by Hand in Logistic Regression

Consider one training sample

$$
x=\begin{bmatrix}1 & 2\end{bmatrix}, \quad y=1
$$

and a logistic regression model with

$$
W=\begin{bmatrix}0.5\\-0.5\end{bmatrix}, \quad b=0.
$$

Use learning rate $\eta=0.1$ and assume $\sigma(-0.5)\approx 0.38$.

1. Compute $z=xW+b$, $\hat{y}$, and the error signal $\hat{y}-y$.
2. Compute the gradient with respect to $W$ for this one sample: $\frac{\partial \ell}{\partial W}=x^T(\hat{y}-y)$.
3. Compute the gradient with respect to $b$.
4. Update $W$ and $b$.

---

## 中文翻译

## 题目：手动计算逻辑回归的一步梯度下降

考虑一个训练样本：

$$
x=\begin{bmatrix}1 & 2\end{bmatrix}, \quad y=1
$$

以及逻辑回归模型：

$$
W=\begin{bmatrix}0.5\\-0.5\end{bmatrix}, \quad b=0.
$$

使用学习率 $\eta=0.1$，假设 $\sigma(-0.5)\approx 0.38$。

1. 计算 $z=xW+b$、$\hat{y}$ 以及误差信号 $\hat{y}-y$。
2. 计算对 $W$ 的梯度（单样本）：$\frac{\partial \ell}{\partial W}=x^T(\hat{y}-y)$。
3. 计算对 $b$ 的梯度。
4. 更新 $W$ 和 $b$。

---

## 标准解答

### 第1题：前向传播计算

**计算线性得分 $z$：**

$$z = xW + b = \begin{bmatrix}1 & 2\end{bmatrix} \begin{bmatrix}0.5\\-0.5\end{bmatrix} + 0$$

$$z = 1 \times 0.5 + 2 \times (-0.5) + 0 = 0.5 - 1.0 = -0.5$$

**计算预测概率 $\hat{y}$：**

$$\hat{y} = \sigma(z) = \sigma(-0.5) \approx 0.38$$

**计算误差信号：**

$$\hat{y} - y = 0.38 - 1 = -0.62$$

误差为负，说明模型预测的概率（0.38）低于真实标签（1），因此梯度下降需要增大权重以提高预测概率。

---

### 第2题：对 $W$ 的梯度

单样本梯度公式（来自 BCE 损失对 sigmoid 的联合求导）：

$$\frac{\partial \ell}{\partial W} = x^T(\hat{y} - y)$$

计算：

$$\frac{\partial \ell}{\partial W} = \begin{bmatrix}1\\2\end{bmatrix} \times (-0.62) = \begin{bmatrix}1 \times (-0.62)\\2 \times (-0.62)\end{bmatrix} = \begin{bmatrix}-0.62\\-1.24\end{bmatrix}$$

---

### 第3题：对 $b$ 的梯度

单样本对偏置的梯度：

$$\frac{\partial \ell}{\partial b} = \hat{y} - y = -0.62$$

---

### 第4题：更新参数

**梯度下降更新规则：** $\theta \leftarrow \theta - \eta \cdot \frac{\partial \ell}{\partial \theta}$

**更新 $W$：**

$$W_{\text{new}} = W - \eta \cdot \frac{\partial \ell}{\partial W} = \begin{bmatrix}0.5\\-0.5\end{bmatrix} - 0.1 \times \begin{bmatrix}-0.62\\-1.24\end{bmatrix}$$

$$W_{\text{new}} = \begin{bmatrix}0.5 + 0.062\\-0.5 + 0.124\end{bmatrix} = \begin{bmatrix}0.562\\-0.376\end{bmatrix}$$

**更新 $b$：**

$$b_{\text{new}} = b - \eta \cdot \frac{\partial \ell}{\partial b} = 0 - 0.1 \times (-0.62) = 0.062$$

**结果汇总：**

| 参数 | 更新前 | 梯度 | 更新后 |
|------|--------|------|--------|
| $w_1$ | 0.5 | -0.62 | **0.562** |
| $w_2$ | -0.5 | -1.24 | **-0.376** |
| $b$ | 0 | -0.62 | **0.062** |

**直觉验证：** 由于真实标签 $y=1$ 而预测 $\hat{y}=0.38 < 0.5$，模型预测偏低。更新后，$w_1$ 增大（正特征 $x_1=1$ 对应），$w_2$ 增大（虽然 $x_2=2$ 对应的 $w_2$ 从 $-0.5$ 变为 $-0.376$，即绝对值减小），偏置 $b$ 增大。这些变化会使下次计算时 $z$ 增大，从而 $\hat{y}$ 更接近 1，符合预期。
