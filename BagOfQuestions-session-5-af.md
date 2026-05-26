## Question: Adam Formulas — First Moment, Second Moment, Update

Adam adapts gradient descent by tracking two moving averages for a gradient $g$: a first moment $m$ and a second moment $v$. Use the update notation with learning rate $\eta$.

1. Write the first moment update formula. Write the second moment update formula.
2. Explain why Adam's $m$ is similar to momentum. Explain why Adam's $v$ is not the same as the momentum velocity $v$.
3. Write the bias-corrected first moment formula $\hat m$. Write the bias-corrected second moment formula $\hat v$.
4. Write the Adam parameter update rule for $W$. Explain the role of $\epsilon$ in the Adam update. List typical default values for $\eta$, $\beta_1$, $\beta_2$, and $\epsilon$.

---

## 中文翻译

**问题：Adam 公式——一阶矩、二阶矩与参数更新**

Adam 通过追踪梯度 $g$ 的两个移动平均来自适应地调整梯度下降：一阶矩 $m$ 和二阶矩 $v$。使用带学习率 $\eta$ 的更新符号。

1. 写出一阶矩更新公式。写出二阶矩更新公式。
2. 解释为什么 Adam 的 $m$ 与动量相似。解释为什么 Adam 的 $v$ 与动量速度 $v$ 不同。
3. 写出偏差修正后的一阶矩公式 $\hat{m}$。写出偏差修正后的二阶矩公式 $\hat{v}$。
4. 写出 Adam 的参数 $W$ 更新规则。解释 $\epsilon$ 在 Adam 更新中的作用。列出 $\eta$、$\beta_1$、$\beta_2$ 和 $\epsilon$ 的典型默认值。

---

## 标准解答

### 第1题：一阶矩与二阶矩更新公式

**一阶矩更新公式（梯度的指数加权移动平均）：**

$$m \leftarrow \beta_1 m + (1-\beta_1) g$$

**二阶矩更新公式（梯度平方的指数加权移动平均）：**

$$v \leftarrow \beta_2 v + (1-\beta_2) g^2$$

其中 $g^2$ 表示梯度的逐元素平方（element-wise square）。

### 第2题：Adam 的 $m$ 与动量的相似性，以及 $v$ 与动量速度的区别

**Adam 的 $m$ 与动量相似的原因：**

动量的速度更新公式为 $v_{\text{momentum}} \leftarrow \beta v + (1-\beta) g$，Adam 的一阶矩 $m \leftarrow \beta_1 m + (1-\beta_1) g$ 形式完全相同，两者都是：
- 对历史梯度做**指数加权移动平均**；
- 都起到平滑梯度、记忆历史方向的作用；
- 都能在梯度方向一致时累积"惯性"，在方向振荡时相互抵消。

因此，Adam 的 $m$ 可以理解为**带偏差修正的动量项**，它提供了平滑后的梯度方向估计。

**Adam 的 $v$ 与动量速度 $v$ 的区别：**

| 对比维度 | 动量速度 $v$ | Adam 的 $v$（二阶矩）|
|----------|-------------|---------------------|
| 追踪对象 | 梯度 $g$ 本身 | 梯度的**平方** $g^2$ |
| 含义 | 历史梯度方向的加权平均 | 历史梯度**幅度/方差**的估计 |
| 用途 | 直接用于参数更新（乘以 $\eta$）| 用于**自适应缩放**学习率 |
| 是否有正负 | 有正有负 | 始终非负（因为是平方） |

Adam 的 $v$ 本质上估计的是梯度的"尺度"，用来实现每个参数维度的自适应学习率：若某维度梯度历来较大，$v$ 大，该维度的有效学习率 $\eta/\sqrt{v}$ 就小（防止步子太大）；反之亦然。

### 第3题：偏差修正后的一阶矩和二阶矩公式

**偏差修正后的一阶矩（bias-corrected first moment）：**

$$\hat{m} = \frac{m}{1-\beta_1^t}$$

**偏差修正后的二阶矩（bias-corrected second moment）：**

$$\hat{v} = \frac{v}{1-\beta_2^t}$$

其中 $t$ 是当前的更新步数（time step）。这两个公式通过除以 $(1-\beta^t)$ 来补偿零初始化导致的系统性低估，使得训练初期（小 $t$）的估计也是无偏的。

### 第4题：Adam 参数更新规则、$\epsilon$ 的作用及默认超参数

**Adam 参数更新规则：**

$$W \leftarrow W - \frac{\eta}{\sqrt{\hat{v}} + \epsilon} \cdot \hat{m}$$

等价地写为：

$$W \leftarrow W - \eta \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}$$

**$\epsilon$ 的作用（数值稳定性常数）：**

$\epsilon$ 是一个极小的正数，加在 $\sqrt{\hat{v}}$ 的分母处，其作用是：
1. **防止除以零**：当某个参数维度的梯度接近零时，$\hat{v} \approx 0$，$\sqrt{\hat{v}} \approx 0$，直接相除会导致数值溢出（NaN/Inf）；加上 $\epsilon$ 可确保分母始终为正。
2. **限制有效学习率上界**：即使 $\hat{v}$ 极小，有效步长也被限制在 $\eta / \epsilon$ 以内，防止极端参数更新。

**典型默认超参数值：**

| 超参数 | 典型默认值 | 含义 |
|--------|-----------|------|
| $\eta$ | $0.001$（即 $10^{-3}$）| 全局学习率 |
| $\beta_1$ | $0.9$ | 一阶矩的指数衰减率 |
| $\beta_2$ | $0.999$ | 二阶矩的指数衰减率 |
| $\epsilon$ | $10^{-8}$ | 数值稳定性常数 |

这些是 Adam 原论文（Kingma & Ba, 2014）中建议的默认值，在大多数深度学习任务中无需调整即可获得良好效果。
