## Question: Bias Correction in Adam

Adam initializes the moving averages $m$ and $v$ at zero. Early in training, this can bias the moving averages toward zero. Adam therefore uses bias-corrected moments:

$$
\hat m = \frac{m}{1-\beta_1^t},
$$

$$
\hat v = \frac{v}{1-\beta_2^t}.
$$

1. Why are $m$ and $v$ biased toward zero at the beginning of training?
2. What is the meaning of the time step $t$? Explain why the correction factor is especially important for small $t$.
3. What happens to $1-\beta_1^t$ as $t$ becomes large? What happens to $1-\beta_2^t$ as $t$ becomes large?
4. Write the full Adam update rule using $\hat m$, $\hat v$, $\eta$, and $\epsilon$.

---

## 中文翻译

**问题：Adam 中的偏差修正**

Adam 将移动平均 $m$ 和 $v$ 初始化为零。在训练初期，这会使移动平均偏向零。因此 Adam 使用偏差修正后的矩：

$$
\hat m = \frac{m}{1-\beta_1^t},
$$

$$
\hat v = \frac{v}{1-\beta_2^t}.
$$

1. 为什么在训练开始时 $m$ 和 $v$ 会偏向零？
2. 时间步 $t$ 的含义是什么？解释为什么修正因子对较小的 $t$ 尤为重要。
3. 当 $t$ 变大时，$1-\beta_1^t$ 会怎样变化？$1-\beta_2^t$ 会怎样变化？
4. 用 $\hat m$、$\hat v$、$\eta$ 和 $\epsilon$ 写出完整的 Adam 参数更新规则。

---

## 标准解答

### 第1题：训练初期 $m$ 和 $v$ 偏向零的原因

Adam 的一阶矩和二阶矩更新公式如下：

$$m \leftarrow \beta_1 m + (1-\beta_1) g$$
$$v \leftarrow \beta_2 v + (1-\beta_2) g^2$$

初始时 $m_0 = 0$，$v_0 = 0$。展开前几步：

- $t=1$：$m_1 = \beta_1 \cdot 0 + (1-\beta_1) g_1 = (1-\beta_1) g_1$
- $t=2$：$m_2 = \beta_1 (1-\beta_1) g_1 + (1-\beta_1) g_2$

可以看出，$m_t$ 是各时刻梯度的指数加权和，但由于初始值为零，前 $t$ 步的权重之和为：

$$\sum_{i=1}^{t} \beta_1^{t-i}(1-\beta_1) = (1-\beta_1)\cdot\frac{1-\beta_1^t}{1-\beta_1} = 1-\beta_1^t$$

当 $t$ 很小时，$1-\beta_1^t \ll 1$（例如 $\beta_1=0.9$，$t=1$ 时为 $0.1$），意味着 $m_t$ 的数值量级远小于真实梯度 $g$ 的量级，即 $m_t$ 系统性地被低估（偏向零）。$v_t$ 同理，因为 $\beta_2$ 通常更接近 1（如 0.999），偏向零的程度更严重。

### 第2题：时间步 $t$ 的含义及修正因子对小 $t$ 的重要性

**时间步 $t$ 的含义：**
$t$ 是自训练开始以来已执行的参数更新次数（即优化步数）。每执行一次参数更新，$t$ 加 1。$t=1$ 表示第一次更新，$t=1000$ 表示已进行了 1000 次更新。

**修正因子对小 $t$ 的重要性：**

修正公式 $\hat{m} = m / (1-\beta_1^t)$ 中，分母 $1-\beta_1^t$ 在 $t$ 小时接近于 0，这个除法操作会显著放大 $m$ 的值，补偿零初始化带来的低估。

数值示例（$\beta_1=0.9$）：
- $t=1$：$1-0.9^1 = 0.1$，$\hat{m} = m/0.1 = 10m$（放大 10 倍）
- $t=5$：$1-0.9^5 \approx 0.41$，$\hat{m} \approx 2.44m$（放大约 2.4 倍）
- $t=20$：$1-0.9^{20} \approx 0.88$，$\hat{m} \approx 1.14m$（几乎不放大）

因此，修正在 $t$ 小时极为关键；若不做修正，初期参数更新步长会严重偏小，导致训练起步缓慢甚至停滞。

### 第3题：$t$ 变大时 $1-\beta_1^t$ 和 $1-\beta_2^t$ 的变化

**对于 $1-\beta_1^t$（$\beta_1 = 0.9$）：**

由于 $0 < \beta_1 < 1$，当 $t \to \infty$ 时，$\beta_1^t \to 0$，因此：

$$1 - \beta_1^t \to 1$$

修正因子趋向 1，即 $\hat{m} \approx m$，偏差修正几乎无效（无需修正），这是合理的，因为此时 $m$ 已经积累了足够多步的梯度信息，零初始化的影响已消散。

**对于 $1-\beta_2^t$（$\beta_2 = 0.999$）：**

同理，$\beta_2^t \to 0$，故：

$$1 - \beta_2^t \to 1$$

由于 $\beta_2$ 更接近 1，这个收敛过程更慢，需要更多步才能使修正因子趋近 1。在训练初期（较小 $t$），对 $v$ 的修正更为关键，因为 $1-\beta_2^t$ 在小 $t$ 时更接近于 0，低估程度更严重。

**结论：** 随着训练步数增加，偏差修正的影响自然消退，Adam 趋向于标准自适应梯度更新。

### 第4题：完整的 Adam 参数更新规则

完整的 Adam 算法（一次更新步骤）：

**步骤1：更新一阶矩（梯度的指数加权平均）**
$$m \leftarrow \beta_1 m + (1-\beta_1) g$$

**步骤2：更新二阶矩（梯度平方的指数加权平均）**
$$v \leftarrow \beta_2 v + (1-\beta_2) g^2$$

**步骤3：偏差修正**
$$\hat{m} = \frac{m}{1-\beta_1^t}$$
$$\hat{v} = \frac{v}{1-\beta_2^t}$$

**步骤4：参数更新**
$$\boxed{W \leftarrow W - \frac{\eta}{\sqrt{\hat{v}} + \epsilon} \cdot \hat{m}}$$

其中：
- $\eta$：全局学习率（典型值 $0.001$）
- $\hat{m}$：偏差修正后的一阶矩（梯度的指数平均，相当于平滑后的梯度方向）
- $\hat{v}$：偏差修正后的二阶矩（梯度平方的指数平均，近似梯度的方差）
- $\sqrt{\hat{v}}$：估计梯度的均方根，用于自适应地缩放各参数的学习率
- $\epsilon$：数值稳定常数（典型值 $10^{-8}$），防止除以零
