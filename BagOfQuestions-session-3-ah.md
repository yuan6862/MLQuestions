## Question: Output Layers Depend on the Task

A neural network's final layer must match the prediction task. Under the row-vector convention, assume the last hidden representation for one example is $a^{(L-1)}$, and the final affine transformation is

$$
z^{(L)} = a^{(L-1)}W^{(L)} + b^{(L)}.
$$

For each case below, write the appropriate output dimension, the usual final activation, and the typical loss formula.

1. **One-output regression.** The target is one continuous number $y \in \mathbb{R}$. What output dimension and final activation should be used? Write the mean squared error loss for one example.
2. **Binary classification.** The target is $y \in \{0,1\}$. If we use one logit, what output dimension and activation should be used? Write the sigmoid formula $\sigma(z)$ and the binary cross-entropy loss for one example.
3. **Multiclass classification with 10 classes.** The target class is $c \in \{0,1,\ldots,9\}$. What output dimension and activation should be used? Write the softmax formula for class $k$ and the cross-entropy loss for one example.

---

## 中文翻译

## 问题：输出层取决于任务

神经网络的最后一层必须与预测任务相匹配。在行向量约定下，假设一个样本的最后一个隐层表示为 $a^{(L-1)}$，最终仿射变换为

$$
z^{(L)} = a^{(L-1)}W^{(L)} + b^{(L)}.
$$

对于下面每种情况，写出合适的输出维度、通常使用的最终激活函数，以及典型的损失函数公式。

1. **单输出回归。** 目标是一个连续数值 $y \in \mathbb{R}$。应使用什么输出维度和最终激活函数？写出单个样本的均方误差损失。
2. **二分类。** 目标是 $y \in \{0,1\}$。如果我们使用一个 logit，应使用什么输出维度和激活函数？写出 sigmoid 公式 $\sigma(z)$ 以及单个样本的二元交叉熵损失。
3. **10 类的多分类。** 目标类别是 $c \in \{0,1,\ldots,9\}$。应使用什么输出维度和激活函数？写出类别 $k$ 的 softmax 公式以及单个样本的交叉熵损失。

---

## 标准解答

### 第 1 题：单输出回归

**输出维度：** 1（输出一个标量）

即 $z^{(L)} \in \mathbb{R}^{1 \times 1}$，$W^{(L)}$ 将隐层表示映射到 1 维。

**最终激活函数：** 无激活函数（恒等变换），即：

$$\hat{y} = z^{(L)}$$

原因：目标 $y$ 是无约束的实数，可以是任意正负值。若施加 sigmoid（输出限制在 $(0,1)$）或 ReLU（仅输出非负值），则无法预测范围之外的目标值。

**均方误差损失（MSE，单样本）：**

$$\ell = (y - \hat{y})^2$$

或等价地：

$$\ell = \frac{1}{2}(y - \hat{y})^2$$

（系数 $\frac{1}{2}$ 是为了求导时消去平方带来的系数 2，两种写法均常见）

**总结：**

| 项目 | 内容 |
|------|------|
| 输出维度 | 1 |
| 最终激活 | 无（恒等） |
| 损失函数 | $\ell = (y - \hat{y})^2$ |

---

### 第 2 题：二分类

**输出维度：** 1（输出一个 logit 标量）

即 $z^{(L)} \in \mathbb{R}^{1 \times 1}$，这是一个未经归一化的实数分数。

**最终激活函数：** Sigmoid

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Sigmoid 将任意实数 logit $z$ 压缩到 $(0, 1)$ 区间，可以解释为"属于类别 1 的概率"：

$$\hat{p} = \sigma(z^{(L)}) = P(y = 1 \mid x)$$

**二元交叉熵损失（BCE，单样本）：**

$$\ell = -\left[y \log \hat{p} + (1 - y) \log(1 - \hat{p})\right]$$

其中：
- $y \in \{0, 1\}$ 是真实标签
- $\hat{p} = \sigma(z^{(L)})$ 是预测为正类的概率
- 当 $y = 1$ 时，损失为 $-\log \hat{p}$（希望 $\hat{p}$ 接近 1）
- 当 $y = 0$ 时，损失为 $-\log(1 - \hat{p})$（希望 $\hat{p}$ 接近 0）

**直觉：** 如果模型以高置信度预测了正确类别，损失接近 0；如果预测错误，损失趋向无穷大。

**总结：**

| 项目 | 内容 |
|------|------|
| 输出维度 | 1 |
| 最终激活 | Sigmoid: $\sigma(z) = \frac{1}{1+e^{-z}}$ |
| 损失函数 | $\ell = -[y \log \hat{p} + (1-y)\log(1-\hat{p})]$ |

---

### 第 3 题：10 类多分类

**输出维度：** 10（每个类别对应一个 logit）

即 $z^{(L)} \in \mathbb{R}^{1 \times 10}$，共 10 个 logit 值 $[z_0, z_1, \ldots, z_9]$，分别对应 10 个数字类别。

**最终激活函数：** Softmax

类别 $k$ 的 softmax 概率为：

$$p_k = \frac{e^{z_k}}{\sum_{j=0}^{9} e^{z_j}}, \quad k \in \{0, 1, \ldots, 9\}$$

Softmax 将 10 个任意实数 logit 转换为 10 个概率，满足：
- 每个 $p_k > 0$
- $\sum_{k=0}^{9} p_k = 1$

**多类交叉熵损失（单样本，正确类别为 $c$）：**

$$\ell = -\log p_c = -\log \frac{e^{z_c}}{\sum_{j=0}^{9} e^{z_j}}$$

推导：完整的交叉熵损失为 $\ell = -\sum_{k=0}^{9} y_k \log p_k$，其中 $y$ 是 one-hot 向量（正确类别位置为 1，其余为 0）。由于 one-hot 向量中只有 $y_c = 1$，其余 $y_k = 0$，求和中只有正确类别项非零，故化简为 $\ell = -\log p_c$。

**直觉：** 损失只关心正确类别的预测概率 $p_c$：
- 若 $p_c$ 接近 1（预测正确且置信），损失接近 0
- 若 $p_c$ 接近 0（预测错误或不确定），损失趋向无穷大

**总结：**

| 项目 | 内容 |
|------|------|
| 输出维度 | 10 |
| 最终激活 | Softmax: $p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$ |
| 损失函数 | $\ell = -\log p_c$（$c$ 为正确类别） |

---

### 三种任务对比总结

| 任务类型 | 输出维度 | 最终激活 | 损失函数 |
|----------|----------|----------|----------|
| 回归（连续值） | 1 | 无（恒等） | MSE: $(y - \hat{y})^2$ |
| 二分类 | 1 | Sigmoid | BCE: $-[y\log\hat{p} + (1-y)\log(1-\hat{p})]$ |
| 多分类（$K$ 类） | $K$ | Softmax | CE: $-\log p_c$ |

**设计原则：** 输出层的激活函数和损失函数必须配套使用，共同保证：1）输出满足任务的数学约束（概率在 $[0,1]$，多类概率之和为 1）；2）梯度信号合理，不会饱和或爆炸。
