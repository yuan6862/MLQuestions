## Question: Binary Cross-Entropy Loss

For binary logistic regression, the model outputs a probability $\hat{y}^{(i)} \in (0,1)$ for each sample $i$, and the label is $y^{(i)} \in \{0,1\}$.

1. Write the binary cross-entropy loss for one training example and the average binary cross-entropy loss over $n$ examples.
2. Simplify the one-example BCE loss for $y=1$ and for $y=0$.
3. Explain why BCE gives a very large penalty when the model is confidently wrong.
4. Draw two curves on the same diagram: loss when $y=1$ as a function of $\hat{y}$, and loss when $y=0$ as a function of $\hat{y}$. Mark where each loss is small or large.

## Question: BCE versus MSE

For logistic regression, one could imagine using mean squared error on the predicted probabilities:

$$
\mathcal{L}_{\mathrm{MSE}}=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}^{(i)}-y^{(i)})^2.
$$

1. Write the MSE loss formula above from memory.
2. Explain two reasons why BCE is usually preferred over MSE for logistic regression.
3. In particular, explain what happens to the MSE gradient signal when sigmoid output is saturated near 0 or 1.

---

## 中文翻译

## 题目一：二元交叉熵损失

对于二分类逻辑回归，模型对每个样本 $i$ 输出概率 $\hat{y}^{(i)} \in (0,1)$，标签为 $y^{(i)} \in \{0,1\}$。

1. 写出单个训练样本的二元交叉熵损失，以及 $n$ 个样本的平均二元交叉熵损失。
2. 分别化简 $y=1$ 和 $y=0$ 时的单样本 BCE 损失。
3. 解释为什么当模型"自信地犯错"时，BCE 会给出非常大的惩罚。
4. 在同一图中画出两条曲线：$y=1$ 时损失关于 $\hat{y}$ 的函数，以及 $y=0$ 时损失关于 $\hat{y}$ 的函数。标出每条曲线损失小或大的区域。

## 题目二：BCE 与 MSE 的比较

对于逻辑回归，可以设想对预测概率使用均方误差：

$$
\mathcal{L}_{\mathrm{MSE}}=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}^{(i)}-y^{(i)})^2.
$$

1. 凭记忆写出上面的 MSE 损失公式。
2. 解释两个 BCE 通常优于 MSE 用于逻辑回归的原因。
3. 特别解释当 sigmoid 输出在接近 0 或 1 处饱和时，MSE 的梯度信号会发生什么。

---

## 标准解答

### 题目一解答

#### 第1题：BCE 损失公式

**单个样本的 BCE 损失：**

$$\ell(\hat{y}, y) = -\left[y \cdot \log(\hat{y}) + (1 - y) \cdot \log(1 - \hat{y})\right]$$

**$n$ 个样本的平均 BCE 损失：**

$$\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \left[y^{(i)} \cdot \log\!\left(\hat{y}^{(i)}\right) + \left(1 - y^{(i)}\right) \cdot \log\!\left(1 - \hat{y}^{(i)}\right)\right]$$

---

#### 第2题：BCE 在 $y=1$ 和 $y=0$ 时的化简

**当 $y = 1$ 时：**

$$\ell = -[1 \cdot \log(\hat{y}) + 0 \cdot \log(1-\hat{y})] = -\log(\hat{y})$$

含义：真实标签为正类，损失是预测概率 $\hat{y}$ 的负对数。$\hat{y}$ 越接近 1，$-\log(\hat{y})$ 越趋近 0；$\hat{y}$ 越接近 0，$-\log(\hat{y})$ 趋向 $+\infty$。

**当 $y = 0$ 时：**

$$\ell = -[0 \cdot \log(\hat{y}) + 1 \cdot \log(1-\hat{y})] = -\log(1 - \hat{y})$$

含义：真实标签为负类，损失是 $1 - \hat{y}$ 的负对数。$\hat{y}$ 越接近 0，$-\log(1-\hat{y})$ 越趋近 0；$\hat{y}$ 越接近 1，损失趋向 $+\infty$。

---

#### 第3题：BCE 对"自信错误"的大惩罚

BCE 使用对数函数，而对数在趋近 0 时趋向 $-\infty$，因此 $-\log$ 在趋近 0 时趋向 $+\infty$。

- **情况1：真实 $y=1$，模型预测 $\hat{y} \approx 0$（自信地预测为负类）**
  $$\ell = -\log(\hat{y}) \to +\infty \text{ 当 } \hat{y} \to 0$$

- **情况2：真实 $y=0$，模型预测 $\hat{y} \approx 1$（自信地预测为正类）**
  $$\ell = -\log(1-\hat{y}) \to +\infty \text{ 当 } \hat{y} \to 1$$

这种"无限惩罚"的设计是有意为之的：它强迫模型在训练时避免对错误方向过于自信，使预测概率校准更好。相比之下，MSE 在最坏情况下惩罚上限仅为 1，无法有效纠正极端错误。

---

#### 第4题：BCE 损失曲线草图描述

```
损失值
 ↑
 |  \  (y=1 时，ŷ→0 损失→∞)
 |   \
 |    \
 |     \____
 |          \_____(y=1 时，ŷ→1 损失→0)
 |
 |          _____(y=0 时，ŷ→0 损失→0)
 |     ____/
 |    /
 |   /
 |  / (y=0 时，ŷ→1 损失→∞)
 +--+----+----+----+--→ ŷ
 0  0.25 0.5  0.75  1
```

**文字描述：**

- **$y=1$ 曲线**（$\ell = -\log\hat{y}$）：从左到右单调递减。当 $\hat{y}=1$ 时损失 $=0$（预测正确），当 $\hat{y} \to 0$ 时损失 $\to +\infty$（自信错误）。
- **$y=0$ 曲线**（$\ell = -\log(1-\hat{y})$）：从左到右单调递增。当 $\hat{y}=0$ 时损失 $=0$（预测正确），当 $\hat{y} \to 1$ 时损失 $\to +\infty$（自信错误）。
- 两条曲线在 $\hat{y}=0.5$ 处相交，损失值均为 $-\log(0.5) \approx 0.693$。

---

### 题目二解答

#### 第1题：MSE 损失公式

$$\mathcal{L}_{\mathrm{MSE}} = \frac{1}{n}\sum_{i=1}^{n}\left(\hat{y}^{(i)} - y^{(i)}\right)^2$$

其中 $\hat{y}^{(i)} = \sigma(z^{(i)})$，$y^{(i)} \in \{0, 1\}$。

---

#### 第2题：BCE 优于 MSE 的两个原因

**原因一：BCE 有正确的概率统计基础（最大似然）**

BCE 损失等价于伯努利分布的**负对数似然**（Negative Log-Likelihood）。最小化 BCE 就是在最大化训练数据在模型下的概率，这是估计概率模型参数的统计学最优准则。MSE 没有此类概率解释，不是分类问题的自然损失函数。

**原因二：BCE 梯度信号更强**

使用 sigmoid + BCE 组合，梯度化简为简洁的 $(\hat{y} - y)$，梯度大小直接反映预测误差。当预测错误时梯度较大，模型会快速调整；当预测接近正确时梯度较小，参数趋于稳定。这种特性使训练高效且稳定。

---

#### 第3题：MSE 梯度在 sigmoid 饱和时的问题

**梯度消失分析：**

MSE 对参数 $W$ 的梯度需要通过链式法则反向传播：

$$\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial W} = \frac{2}{n} \sum_i (\hat{y}^{(i)} - y^{(i)}) \cdot \underbrace{\sigma'(z^{(i)})}_{\text{sigmoid 导数}} \cdot x^{(i)}$$

其中 sigmoid 的导数为：

$$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$

**饱和时的问题：**

当 sigmoid 输出接近 0 或 1 时（即模型对预测非常"自信"时）：

- 若 $\hat{y} \approx 0$：$\sigma'(z) = \hat{y}(1-\hat{y}) \approx 0 \cdot 1 = 0$
- 若 $\hat{y} \approx 1$：$\sigma'(z) = \hat{y}(1-\hat{y}) \approx 1 \cdot 0 = 0$

两种情况下梯度 $\approx 0$，参数几乎不更新。这意味着：即使模型**自信地犯错**（例如 $y=0$ 但 $\hat{y} \approx 1$），MSE 的梯度也几乎为零，模型无法从这个错误中学习，训练陷入停滞。

**BCE 的解决：** 使用 sigmoid + BCE 时，梯度为 $(\hat{y} - y)$，不含 $\sigma'(z)$ 因子，梯度消失问题被完全消除。
