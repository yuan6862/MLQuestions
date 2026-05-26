## Question: Comparison of Gradient Optimization Algorithms

Optimization algorithms use gradient information to update parameters and minimize loss. Let $W$ be the weight parameter matrix, $\eta > 0$ be the learning rate, and $g$ be the gradient or mini-batch gradient calculated with respect to $W$.

1. Write out the standard mathematical update rule for basic gradient descent using the left-arrow ($\leftarrow$) notation. Explain how mini-batch Stochastic Gradient Descent (SGD) changes how the gradient vector $g$ is computed compared to full-batch Gradient Descent.
2. Write out the complete mathematical update formulas for **Momentum** optimization using a velocity variable $v$ and friction hyperparameter $\beta$. Next, write the formulas for **Adam** optimization, explicitly showing the moving averages of the first moment ($m$), the second moment ($v$), their bias corrections, and the final parameter update rule.
3. Sketch four separate optimization trajectories (paths) in a two-dimensional parameter space $(w_1, w_2)$ representing the convergence behavior of full-batch GD, mini-batch SGD, Momentum, and Adam. Assuming a massive dataset, state which of these methods produces the smoothest path and which requires the highest computational cost *per single parameter update*.
4. Identify which of these four optimization techniques are specifically engineered to mitigate the negative effects of high-variance, noisy gradient steps. Briefly explain the mechanism they use to achieve this stability.

---

## 中文翻译

**问题：梯度优化算法对比**

优化算法使用梯度信息来更新参数并最小化损失。设 $W$ 为权重参数矩阵，$\eta > 0$ 为学习率，$g$ 为关于 $W$ 计算的梯度或小批量梯度。

1. 用左箭头（$\leftarrow$）符号写出基本梯度下降的标准数学更新规则。解释与全批量梯度下降相比，小批量随机梯度下降（SGD）如何改变了梯度向量 $g$ 的计算方式。
2. 使用速度变量 $v$ 和摩擦超参数 $\beta$，写出**动量（Momentum）**优化的完整数学更新公式。然后写出 **Adam** 优化的公式，明确展示一阶矩（$m$）、二阶矩（$v$）的移动平均、它们的偏差修正以及最终的参数更新规则。
3. 在二维参数空间 $(w_1, w_2)$ 中，画出四条独立的优化轨迹，分别表示全批量 GD、小批量 SGD、Momentum 和 Adam 的收敛行为。假设数据集非常大，说明哪种方法产生最平滑的路径，哪种方法在每次单次参数更新时计算代价最高。
4. 指出这四种优化技术中，哪些专门设计用于缓解高方差、噪声梯度步骤的负面影响。简要解释它们用于实现稳定性的机制。

---

## 标准解答

### 第1题：基本梯度下降更新规则，以及小批量 SGD 的梯度计算差异

**基本梯度下降更新规则：**

$$W \leftarrow W - \eta g$$

其中 $g = \frac{\partial \mathcal{L}}{\partial W}$ 是损失关于参数的梯度。

**小批量 SGD 与全批量 GD 的梯度计算差异：**

- **全批量梯度下降**：$g = \frac{1}{n}\sum_{i=1}^{n}\frac{\partial \ell^{(i)}}{\partial W}$，使用训练集中**全部 $n$ 个样本**计算梯度，得到的是精确（无偏）梯度。

- **小批量 SGD**：$g = \frac{1}{B}\sum_{i \in \mathcal{B}}\frac{\partial \ell^{(i)}}{\partial W}$，每次从训练集中**随机抽取 $B$ 个样本**（$B \ll n$）构成小批量 $\mathcal{B}$，仅用这 $B$ 个样本计算梯度，得到的是全梯度的**随机近似（有噪声的无偏估计）**。

核心区别：小批量 SGD 的 $g$ 是真实梯度的带噪声估计，方差为 $\sigma^2/B$；全批量 GD 的 $g$ 方差接近零但计算开销与 $n$ 成正比。

### 第2题：Momentum 和 Adam 的完整公式

**Momentum 优化公式：**

$$v \leftarrow \beta v + (1-\beta) g$$
$$W \leftarrow W - \eta v$$

其中 $v$ 初始化为零，$\beta$ 为动量系数（如 0.9），$\eta$ 为学习率。

**Adam 优化公式（完整版）：**

*步骤1：更新一阶矩（梯度的指数加权平均）*
$$m \leftarrow \beta_1 m + (1-\beta_1) g$$

*步骤2：更新二阶矩（梯度平方的指数加权平均）*
$$v \leftarrow \beta_2 v + (1-\beta_2) g^2$$

*步骤3：偏差修正*
$$\hat{m} = \frac{m}{1-\beta_1^t}, \quad \hat{v} = \frac{v}{1-\beta_2^t}$$

*步骤4：参数更新*
$$W \leftarrow W - \frac{\eta}{\sqrt{\hat{v}} + \epsilon} \cdot \hat{m}$$

其中典型默认值：$\beta_1=0.9$，$\beta_2=0.999$，$\epsilon=10^{-8}$，$\eta=0.001$。

### 第3题：四种算法的优化轨迹对比

**四条优化轨迹示意（在 $w_1$-$w_2$ 参数空间，设最优点为 ★）：**

```
w_2
 |
 |  ①全批量 GD（最平滑）：
 |   起点 *──────────────★
 |
 |  ②动量 Momentum（平滑+加速）：
 |   起点 *─────────────★  （初期可能略微越冲，但整体平滑）
 |            ↑ 沿一致梯度方向加速，穿越峡谷更快
 |
 |  ③小批量 SGD（锯齿状）：
 |   起点 *~\~\~\~\~\~\~★  （曲折路径，高噪声）
 |
 |  ④Adam（平滑+自适应，各维度独立缩放）：
 |   起点 *──────────────★  （各维度步长自适应，路径较平滑）
 |
 +-----------------------------------> w_1
```

**最平滑路径：** 全批量梯度下降（Full-batch GD）
- 原因：每次使用全部数据计算精确梯度，更新方向始终指向真实损失下降最快的方向，无随机噪声干扰。

**每次单次参数更新计算代价最高：** 全批量梯度下降（Full-batch GD）
- 原因：在海量数据集下，每次更新需要遍历全部 $n$ 个样本，计算时间与 $n$ 成正比，当 $n$ 为百万甚至亿级时，单次更新代价极其高昂。

### 第4题：专门设计用于缓解高方差噪声梯度的技术

在四种方法中，**Momentum（动量）** 和 **Adam** 专门设计用于缓解高方差、噪声梯度的负面影响：

**1. Momentum（动量）的稳定机制：**

Momentum 通过计算梯度的**指数加权移动平均** $v \leftarrow \beta v + (1-\beta) g$ 来平滑梯度信号：
- 在梯度方向一致时，$v$ 累积并放大有效步长，加速收敛；
- 在梯度方向振荡（高方差噪声）时，正负梯度在 $v$ 中相互抵消，抑制了震荡，减小了该方向的有效步长。
- 结果：噪声梯度对最终参数更新的影响被"时间平均"所削弱，轨迹更平滑。

**2. Adam 的稳定机制：**

Adam 结合了两层稳定机制：
- **一阶矩 $m$（动量平滑）**：同 Momentum，对梯度方向做指数加权平均，抑制振荡。
- **二阶矩 $v$（自适应学习率缩放）**：追踪梯度平方的历史，估计各参数维度的梯度方差。对于历史梯度方差大（噪声多）的维度，$\sqrt{\hat{v}}$ 大，有效学习率 $\eta/\sqrt{\hat{v}}$ 自动缩小；对于梯度稳定的维度，有效学习率自动较大。这种**逐参数维度的自适应步长**大幅降低了噪声梯度对参数更新的不稳定影响。

**全批量 GD 和小批量 SGD 不专门针对梯度噪声设计**：全批量 GD 直接用精确梯度更新，小批量 SGD 则完全不做噪声缓解，直接使用带噪声的梯度估计。
