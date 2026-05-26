## Question: Logistic Regression Boundary and Losses

Consider binary logistic regression with two features. Under the row-vector convention, one example has $x \in \mathbb{R}^{1 \times 2}$, weights $W \in \mathbb{R}^{2 \times 1}$, bias $b \in \mathbb{R}^{1 \times 1}$, logit $z=xW+b$, and probability $\hat y=\sigma(z)$.

1. Write the equation of the decision boundary when the classification threshold is 0.5, and state what is special about this boundary in two dimensions.
2. Write the binary cross-entropy loss for one example and for $n$ examples.
3. Write the mean squared error loss that would be obtained if MSE were used with logistic regression probabilities.
4. Explain why binary cross-entropy is usually preferred over MSE for logistic regression.

---

## 中文翻译

## 题目：逻辑回归的决策边界与损失函数

考虑二特征的二分类逻辑回归模型。按照行向量约定，一个样本的特征为 $x \in \mathbb{R}^{1 \times 2}$，权重为 $W \in \mathbb{R}^{2 \times 1}$，偏置为 $b \in \mathbb{R}^{1 \times 1}$，线性得分为 $z=xW+b$，预测概率为 $\hat y=\sigma(z)$。

1. 当分类阈值为 0.5 时，写出决策边界的方程，并说明该边界在二维空间中有何特殊性质。
2. 写出单个样本的二元交叉熵损失，以及 $n$ 个样本的平均二元交叉熵损失。
3. 如果对逻辑回归的预测概率使用均方误差，写出对应的 MSE 损失公式。
4. 解释为什么在逻辑回归中，二元交叉熵通常优于均方误差。

---

## 标准解答

### 第1题：决策边界方程及其几何特性

**决策边界的推导：**

分类阈值为 0.5 意味着预测概率 $\hat{y} = 0.5$ 时正好处于边界上。

$$\hat{y} = \sigma(z) = 0.5$$

由于 sigmoid 函数 $\sigma(z) = 0.5$ 当且仅当 $z = 0$，所以决策边界满足：

$$z = 0 \implies xW + b = 0$$

展开为分量形式（令 $W = [w_1, w_2]^T$，$x = [x_1, x_2]$）：

$$\boxed{w_1 x_1 + w_2 x_2 + b = 0}$$

**二维空间中的特殊性质：**

这是一条**直线**（线性边界）。尽管逻辑回归使用了非线性的 sigmoid 函数，其决策边界在特征空间中仍然是线性的（二维是直线，三维是平面，更高维是超平面）。这意味着标准逻辑回归只能解决**线性可分**的二分类问题，无法自动拟合曲线或圆形边界。

---

### 第2题：二元交叉熵损失

**单个样本的 BCE 损失：**

$$\ell(\hat{y}, y) = -\left[y \cdot \log(\hat{y}) + (1 - y) \cdot \log(1 - \hat{y})\right]$$

其中 $y \in \{0, 1\}$ 是真实标签，$\hat{y} \in (0, 1)$ 是预测概率。

**$n$ 个样本的平均 BCE 损失：**

$$\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \left[y^{(i)} \cdot \log(\hat{y}^{(i)}) + (1 - y^{(i)}) \cdot \log(1 - \hat{y}^{(i)})\right]$$

**直觉理解：**
- 当 $y=1$ 时，损失为 $-\log(\hat{y})$：预测概率越接近 1，损失越小；预测概率接近 0，损失趋向无穷大。
- 当 $y=0$ 时，损失为 $-\log(1 - \hat{y})$：预测概率越接近 0，损失越小；预测概率接近 1，损失趋向无穷大。

---

### 第3题：使用逻辑回归概率的 MSE 损失

$$\mathcal{L}_{\text{MSE}} = \frac{1}{n} \sum_{i=1}^{n} \left(\hat{y}^{(i)} - y^{(i)}\right)^2$$

其中 $\hat{y}^{(i)} = \sigma(z^{(i)})$ 是 sigmoid 输出的概率，$y^{(i)} \in \{0, 1\}$。

---

### 第4题：BCE 优于 MSE 的原因

**原因一：梯度消失问题（最核心原因）**

当 sigmoid 输出饱和（$\hat{y}$ 接近 0 或 1）时，sigmoid 的导数 $\sigma'(z) = \sigma(z)(1-\sigma(z))$ 趋近于 0。

- 对于 MSE，梯度包含因子 $\sigma'(z)$，因此在饱和区域梯度几乎为零，参数几乎无法更新，训练极其缓慢。
- 对于 BCE，当使用 sigmoid + BCE 组合时，梯度化简为 $(\hat{y} - y)$，不包含 sigmoid 导数因子，**梯度信号不会消失**，训练稳定高效。

**原因二：BCE 符合最大似然估计的原理**

BCE 损失等价于对伯努利分布的**负对数似然（Negative Log-Likelihood）**最小化。从统计学角度，最大化似然是估计概率模型参数的最优方式，而 MSE 没有这种概率解释。

**原因三：BCE 的惩罚更合理**

BCE 对"自信但错误"的预测施加非常大的惩罚（趋向无穷大），这促使模型对不确定的样本保持谨慎，输出合理的概率值。MSE 的最大惩罚仅为 1（当 $\hat{y}=1, y=0$ 或反之时），惩罚力度不够，不足以纠正严重错误的预测。
