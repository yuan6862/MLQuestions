## Question: Linear Regression as a Computation Graph

Treat linear regression with one output as a one-layer neural network with identity activation. For one example, use the row-vector convention

$$
z=xW+b,
$$

$$
\hat y=z,
$$

where $x \in \mathbb{R}^{1 \times d}$, $W \in \mathbb{R}^{d \times 1}$, $b \in \mathbb{R}^{1 \times 1}$, and $y \in \mathbb{R}^{1 \times 1}$. The per-example squared-error loss is

$$
\ell=(\hat y-y)^2.
$$

1. Draw the computation graph from $x$ to $z$ to $\hat y$ to $\ell$ and label the identity activation.
2. Compute $\frac{\partial \ell}{\partial \hat y}$ and $\frac{\partial \hat y}{\partial z}$.
3. Use the chain rule to compute $\delta=\frac{\partial \ell}{\partial z}$.
4. Write $\frac{\partial \ell}{\partial W}$ in terms of $x^T$ and $\delta$, and write $\frac{\partial \ell}{\partial b}$.

---

## 中文翻译

**问题：线性回归作为计算图**

将单输出线性回归视为带恒等激活的单层神经网络。对于单个样本，使用行向量约定（见原题公式）。每个样本的平方误差损失为 $\ell=(\hat y-y)^2$。

1. 画出从 $x$ 到 $z$ 到 $\hat y$ 到 $\ell$ 的计算图，并标注恒等激活。
2. 计算 $\frac{\partial \ell}{\partial \hat y}$ 和 $\frac{\partial \hat y}{\partial z}$。
3. 使用链式法则计算 $\delta=\frac{\partial \ell}{\partial z}$。
4. 用 $x^T$ 和 $\delta$ 表示 $\frac{\partial \ell}{\partial W}$，并写出 $\frac{\partial \ell}{\partial b}$。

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
      │  z = x·W + b     │  ← 线性变换（仿射）
      └────────┬─────────┘
               │
               ▼
      ┌──────────────────┐
      │  ŷ = z           │  ← 恒等激活（identity），不做任何变换
      └────────┬─────────┘
               │
               ▼  与真实标签 y 比较
      ┌──────────────────┐
      │  ℓ = (ŷ - y)²   │  ← 平方误差损失
      └──────────────────┘

前向：x → z → ŷ → ℓ
反向：∂ℓ/∂ŷ → ∂ℓ/∂z=δ → ∂ℓ/∂W, ∂ℓ/∂b
```

---

### 第2题

**计算偏导数：**

对损失 $\ell = (\hat{y} - y)^2$ 关于 $\hat{y}$ 求导：

$$
\frac{\partial \ell}{\partial \hat{y}} = 2(\hat{y} - y)
$$

对恒等激活 $\hat{y} = z$ 关于 $z$ 求导：

$$
\frac{\partial \hat{y}}{\partial z} = 1
$$

（恒等激活的导数处处为 1，不改变梯度大小，也不引入非线性。）

---

### 第3题

**链式法则计算 $\delta$：**

$$
\delta = \frac{\partial \ell}{\partial z} = \frac{\partial \ell}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} = 2(\hat{y} - y) \cdot 1 = 2(\hat{y} - y)
$$

$\delta$ 即"误差信号"：
- 当 $\hat{y} > y$（预测偏高），$\delta > 0$，梯度下降会减小预测值
- 当 $\hat{y} < y$（预测偏低），$\delta < 0$，梯度下降会增大预测值
- 当 $\hat{y} = y$（预测准确），$\delta = 0$，参数不再更新

---

### 第4题

**关于 $W$ 和 $b$ 的梯度：**

由链式法则，对 $z = xW + b$ 关于 $W$ 和 $b$ 求导，再结合 $\delta = \frac{\partial \ell}{\partial z}$：

$$
\frac{\partial \ell}{\partial W} = \frac{\partial z}{\partial W}^T \cdot \delta = x^T \cdot \delta
$$

其中：
- $x^T$ 形状为 $(d \times 1)$，$\delta$ 形状为 $(1 \times 1)$，结果形状为 $(d \times 1)$，与 $W$ 形状一致 ✓

$$
\frac{\partial \ell}{\partial b} = \delta
$$

其中：
- $\delta$ 形状为 $(1 \times 1)$，与 $b$ 形状一致 ✓

**梯度的直觉解释：**
- $\frac{\partial \ell}{\partial W} = x^T \delta$：每个权重的梯度正比于该权重对应输入特征的值 $x_j$ 与误差信号 $\delta$ 的乘积。输入越大、误差越大，对应权重的更新幅度越大。
- $\frac{\partial \ell}{\partial b} = \delta$：偏置的梯度就是误差信号本身，与输入无关，偏置统一地"移动"整个预测值。

**梯度下降更新（学习率 $\eta$）：**

$$
W \leftarrow W - \eta \cdot x^T \delta, \quad b \leftarrow b - \eta \cdot \delta
$$
