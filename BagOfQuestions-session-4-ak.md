## Question: Logistic Regression as a Sigmoid Computation Graph

Treat binary logistic regression as a one-layer neural network with sigmoid activation. For one example,

$$
z=xW+b,
$$

$$
\hat y=\sigma(z)=\frac{1}{1+e^{-z}},
$$

where $x \in \mathbb{R}^{1 \times d}$, $W \in \mathbb{R}^{d \times 1}$, $b \in \mathbb{R}^{1 \times 1}$, and $y \in \{0,1\}$. The binary cross-entropy loss is

$$
\ell=-\left[y\log(\hat y)+(1-y)\log(1-\hat y)\right].
$$

1. Draw the computation graph from $x$ to $z$ to $\hat y$ to $\ell$.
2. Write $\frac{\partial \ell}{\partial \hat y}$ and $\frac{\partial \hat y}{\partial z}$.
3. Multiply these two derivatives and simplify to get $\delta=\frac{\partial \ell}{\partial z}=\hat y-y$.
4. Write $\frac{\partial \ell}{\partial W}=x^T\delta$ and $\frac{\partial \ell}{\partial b}=\delta$. Explain why this error signal is simpler than the two separate derivatives look at first.

---

## 中文翻译

**问题：逻辑回归作为 Sigmoid 计算图**

将二分类逻辑回归视为带 sigmoid 激活的单层神经网络。对于单个样本（见原题公式），二元交叉熵损失为（见原题公式）。

1. 画出从 $x$ 到 $z$ 到 $\hat{y}$ 到 $\ell$ 的计算图。
2. 写出 $\frac{\partial \ell}{\partial \hat{y}}$ 和 $\frac{\partial \hat{y}}{\partial z}$。
3. 将这两个导数相乘并化简，得到 $\delta=\frac{\partial \ell}{\partial z}=\hat{y}-y$。
4. 写出 $\frac{\partial \ell}{\partial W}=x^T\delta$ 和 $\frac{\partial \ell}{\partial b}=\delta$。解释为什么这个误差信号比初看时两个分离的导数更简单。

---

## 标准解答

### 第1题

**计算图示意：**

```
x (1×d)    W (d×1)    b (1×1)
    \          |          /
     \         |         /
      ▼        ▼        ▼
      ┌──────────────────┐
      │  z = x·W + b     │  ← 线性变换
      └────────┬─────────┘
               │
               ▼
      ┌──────────────────┐
      │  ŷ = σ(z)        │  ← Sigmoid 激活，输出∈(0,1)
      └────────┬─────────┘
               │
               ▼  与真实标签 y∈{0,1} 比较
      ┌──────────────────────────────┐
      │  ℓ = -[y·log(ŷ)+(1-y)·log(1-ŷ)] │  ← 二元交叉熵损失
      └──────────────────────────────┘

前向：x → z → ŷ → ℓ
反向：δ=∂ℓ/∂z → ∂ℓ/∂W=x^Tδ, ∂ℓ/∂b=δ
```

---

### 第2题

**计算偏导数：**

对损失 $\ell = -[y\log(\hat{y}) + (1-y)\log(1-\hat{y})]$ 关于 $\hat{y}$ 求导：

$$
\frac{\partial \ell}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}}
$$

对 sigmoid $\hat{y} = \sigma(z) = \frac{1}{1+e^{-z}}$ 关于 $z$ 求导：

$$
\frac{\partial \hat{y}}{\partial z} = \sigma(z)(1-\sigma(z)) = \hat{y}(1-\hat{y})
$$

---

### 第3题

**链式法则化简 $\delta$：**

$$
\delta = \frac{\partial \ell}{\partial z} = \frac{\partial \ell}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z}
= \left(-\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}}\right) \cdot \hat{y}(1-\hat{y})
$$

展开：

$$
= -y(1-\hat{y}) + (1-y)\hat{y}
= -y + y\hat{y} + \hat{y} - y\hat{y}
= \hat{y} - y
$$

$$
\boxed{\delta = \hat{y} - y}
$$

这是一个极其简洁的结果：**sigmoid + 二元交叉熵的组合梯度等于预测值与真实标签之差。**

---

### 第4题

**关于 $W$ 和 $b$ 的梯度：**

$$
\frac{\partial \ell}{\partial W} = x^T \cdot \delta = x^T (\hat{y} - y)
$$

$$
\frac{\partial \ell}{\partial b} = \delta = \hat{y} - y
$$

**为什么结果比两个分离的导数更简单：**

初看时，$\frac{\partial \ell}{\partial \hat{y}}$ 是一个含分数的复杂表达式 $\left(-\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}}\right)$，而 $\frac{\partial \hat{y}}{\partial z} = \hat{y}(1-\hat{y})$ 也含有乘积。两者相乘时，分子分母恰好大量约分，最终消去所有 $\hat{y}(1-\hat{y})$ 因子，只剩下 $\hat{y} - y$。

这种简化不是巧合，而是**sigmoid 激活函数与二元交叉熵损失函数的数学配对性**（conjugacy）的体现：
- sigmoid 是二元交叉熵的自然链接函数（canonical link function）
- 它们组合的梯度正好等于残差（预测值减真实值）
- 这使得实现极其简洁：无需单独实现两个导数再相乘，只需计算 `y_hat - y`
- 数值稳定性也更好：避免了中间计算 $\log(\hat{y})$ 在 $\hat{y} \to 0$ 时的精度问题

同样的配对在 softmax + 多类别交叉熵中也成立：梯度同样简化为 $\hat{Y} - Y$（预测概率减去 one-hot 标签）。
