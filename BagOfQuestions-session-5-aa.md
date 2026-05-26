## Question: From Gradient to Parameter Update

During neural-network training, suppose the loss over the current mini-batch is $\mathcal{L}$ and the gradient for a weight matrix is

$$
g = \frac{\partial \mathcal{L}}{\partial W}.
$$

The learning rate is $\eta$, and gradient descent uses the update notation

$$
W \leftarrow W - \eta g.
$$

1. Explain why computing a gradient is not the same thing as learning.
2. In one sentence, explain why the update moves in the negative gradient direction. Draw a one-dimensional loss curve and label the current parameter value, the gradient direction, the negative-gradient direction, and the updated parameter value.
3. Explain the role of the learning rate $\eta$. If one scalar weight has value $W=2.0$, gradient $g=0.5$, and learning rate $\eta=0.1$, compute the updated value of $W$.
4. If one scalar weight has value $W=2.0$, gradient $g=-0.5$, and learning rate $\eta=0.1$, compute the updated value of $W$. Explain why the sign of the gradient changes the update direction.

---

## 中文翻译

**问题：从梯度到参数更新**

在神经网络训练过程中，假设当前小批量上的损失为 $\mathcal{L}$，某权重矩阵的梯度为

$$
g = \frac{\partial \mathcal{L}}{\partial W}.
$$

学习率为 $\eta$，梯度下降使用如下更新规则：

$$
W \leftarrow W - \eta g.
$$

1. 解释为什么计算梯度与"学习"不是同一回事。
2. 用一句话解释为什么参数更新沿负梯度方向移动。画一条一维损失曲线，标注当前参数值、梯度方向、负梯度方向以及更新后的参数值。
3. 解释学习率 $\eta$ 的作用。若某标量权重 $W=2.0$，梯度 $g=0.5$，学习率 $\eta=0.1$，计算更新后的 $W$ 值。
4. 若某标量权重 $W=2.0$，梯度 $g=-0.5$，学习率 $\eta=0.1$，计算更新后的 $W$ 值。解释为什么梯度的符号会改变更新方向。

---

## 标准解答

### 第1题：计算梯度与"学习"的区别

计算梯度只是求出当前参数处损失函数对各参数的偏导数，它仅告诉我们损失在当前位置的变化方向和速率，是一种**诊断信息**，本身并不改变任何参数。

"学习"是指利用梯度信息实际地**修改参数**（执行 $W \leftarrow W - \eta g$），使模型在下一次前向传播时产生更小的损失。没有参数更新步骤，梯度就只是一个数值计算结果，模型的行为不会有任何改变。

类比：梯度好比体检报告指出你哪里需要改善，但只看报告不采取行动（锻炼、饮食调整）并不等于身体真正变好了。学习 = 看报告（计算梯度）+ 采取行动（更新参数）。

### 第2题：为何沿负梯度方向更新

**一句话解释：** 梯度指向损失函数值增大最快的方向，所以沿负梯度方向移动能最快降低损失。

**一维损失曲线示意（文字描述）：**

```
损失 L
  |        *
  |      *   *
  |    *       *
  |  *           *
  |*               *
  +-----|-----|----|-----> W
     W_updated  W_current

  在 W_current 处：
  - 梯度方向（切线斜率为正）→ 指向右侧（损失增大）
  - 负梯度方向 ← 指向左侧（损失减小）
  - W_updated = W_current - η·g，位于 W_current 左侧
```

梯度 $g > 0$ 时，曲线在当前点向右上倾斜，说明向右走损失增加，应向左走（负梯度方向）以减小损失。

### 第3题：学习率的作用及数值计算

**学习率 $\eta$ 的作用：**
学习率控制每次参数更新的**步长大小**。
- $\eta$ 太大：步子迈得过大，可能跨过最小值点，导致损失震荡甚至发散。
- $\eta$ 太小：步子太小，收敛速度极慢，训练时间过长。
- 合适的 $\eta$：在合理步数内平稳收敛到（局部）最小值。

**数值计算（$g > 0$ 的情况）：**

$$W_{\text{new}} = W - \eta \cdot g = 2.0 - 0.1 \times 0.5 = 2.0 - 0.05 = \boxed{1.95}$$

解读：梯度为正（损失随 $W$ 增大而增大），所以参数向左（减小）移动 0.05，新值为 1.95。

### 第4题：梯度符号为负时的更新及方向解释

**数值计算（$g < 0$ 的情况）：**

$$W_{\text{new}} = W - \eta \cdot g = 2.0 - 0.1 \times (-0.5) = 2.0 + 0.05 = \boxed{2.05}$$

**为何梯度符号改变更新方向：**

更新规则 $W \leftarrow W - \eta g$ 中，$-\eta g$ 的符号由 $g$ 的符号决定：

- 当 $g > 0$（损失随 $W$ 增大而增大）：$-\eta g < 0$，参数**减小**，向损失下降方向移动。
- 当 $g < 0$（损失随 $W$ 增大而减小，即当前 $W$ 偏小）：$-\eta g > 0$，参数**增大**，同样向损失下降方向移动。

本质上，负梯度总是指向损失减小最快的方向，梯度符号的正负正好描述了当前参数处损失曲线的斜率方向，更新规则自动将参数推向损失更低的区域。
