## Question: Inverted Dropout Formula and Expectation

In our own NumPy neural-network implementation, inverted dropout randomly drops activations during training and scales the surviving activations so that no extra scaling is needed during inference. Let $p$ be the drop probability. For one activation coordinate $a_i$, sample a binary keep mask

$$
m_i \sim \operatorname{Bernoulli}(1-p),
$$

where $m_i=1$ means the activation is kept and $m_i=0$ means it is dropped. The inverted-dropout output is

$$
\tilde a_i = a_i\frac{m_i}{1-p}.
$$

1. Draw a small neural network layer before and after dropout, showing which units are kept and which units are dropped.
2. Explain why inverted dropout divides by $1-p$ during training.
3. Show the expectation calculation proving that $\mathbb{E}[\tilde a_i]=a_i$.
4. State what happens to the dropout layer during evaluation/inference.

---

## 中文翻译

### 问题：倒置 Dropout 公式与期望证明

在我们自己基于 NumPy 实现的神经网络中，倒置 Dropout（Inverted Dropout）在训练时随机丢弃激活值，并对存活的激活值进行缩放，从而在推理时无需额外缩放。设 $p$ 为丢弃概率。对于一个激活值坐标 $a_i$，采样一个二值保留掩码

$$
m_i \sim \operatorname{Bernoulli}(1-p),
$$

其中 $m_i=1$ 表示该激活值被保留，$m_i=0$ 表示该激活值被丢弃。倒置 Dropout 的输出为

$$
\tilde a_i = a_i\frac{m_i}{1-p}.
$$

1. 画出一个小型神经网络层在 Dropout 前后的示意图，标明哪些单元被保留，哪些被丢弃。
2. 解释倒置 Dropout 为什么要在训练时除以 $(1-p)$。
3. 用期望计算证明 $\mathbb{E}[\tilde a_i]=a_i$。
4. 说明 Dropout 层在评估/推理阶段的行为。

---

## 标准解答

**第1题：Dropout 前后神经网络层示意图**

Dropout 前（所有单元均处于激活状态）：

```
上一层         当前层（4个神经元）      下一层
  o ──────────── [o] 神经元1
  o ──────────── [o] 神经元2  ──────────── o
  o ──────────── [o] 神经元3
  o ──────────── [o] 神经元4
```

Dropout 后（例如 $p=0.5$，随机丢弃两个神经元，用 [×] 表示）：

```
上一层         当前层（2保留，2丢弃）    下一层
  o ──────────── [o] 神经元1（保留，输出 = a₁/(1-p)）
  o ──────────── [×] 神经元2（丢弃，输出 = 0）  ──── o
  o ──────────── [o] 神经元3（保留，输出 = a₃/(1-p)）
  o ──────────── [×] 神经元4（丢弃，输出 = 0）
```

- 被丢弃的神经元（[×]）：$m_i = 0$，输出为 0，不参与本次前向传播与反向传播。
- 被保留的神经元（[o]）：$m_i = 1$，输出被放大为 $a_i / (1-p)$。

**第2题：为什么倒置 Dropout 要在训练时除以 $(1-p)$？**

目的是**在训练阶段就补偿激活值的期望缩减**，从而使推理阶段无需任何额外调整。

具体原因如下：

如果只做简单的随机丢弃（不除以 $(1-p)$），对于每个激活值 $a_i$：
- 以概率 $(1-p)$ 保留，输出为 $a_i$。
- 以概率 $p$ 丢弃，输出为 $0$。
- 期望输出为：$\mathbb{E}[\text{简单 Dropout 输出}] = (1-p) \cdot a_i + p \cdot 0 = (1-p) \cdot a_i$。

这意味着训练时激活值的期望只有 $(1-p) \cdot a_i$，比 $a_i$ 小。如果推理时不做任何缩放直接使用原始激活值 $a_i$，则推理时激活值的期望为 $a_i$，远大于训练时的期望 $(1-p) \cdot a_i$，导致**训练与推理阶段激活值分布不一致**，模型预测出现偏差。

倒置 Dropout 通过在训练时除以 $(1-p)$，将保留神经元的输出放大，使期望激活值在训练阶段就等于 $a_i$（见第3题证明），因此推理时可以直接使用原始激活值，无需任何修改。

**第3题：期望计算证明 $\mathbb{E}[\tilde a_i] = a_i$**

已知：
- $m_i \sim \operatorname{Bernoulli}(1-p)$，即 $P(m_i=1) = 1-p$，$P(m_i=0) = p$。
- $\tilde a_i = a_i \cdot \dfrac{m_i}{1-p}$，其中 $a_i$ 是确定的（非随机变量）。

计算期望：

$$
\mathbb{E}[\tilde a_i] = \mathbb{E}\!\left[a_i \cdot \frac{m_i}{1-p}\right]
$$

由于 $a_i$ 和 $\dfrac{1}{1-p}$ 都是常数，可以提到期望符号外：

$$
= \frac{a_i}{1-p} \cdot \mathbb{E}[m_i]
$$

由于 $m_i \sim \operatorname{Bernoulli}(1-p)$，其期望为：

$$
\mathbb{E}[m_i] = 1 \cdot P(m_i=1) + 0 \cdot P(m_i=0) = 1 \cdot (1-p) + 0 \cdot p = 1-p
$$

代入：

$$
\mathbb{E}[\tilde a_i] = \frac{a_i}{1-p} \cdot (1-p) = a_i
$$

**结论：** $\mathbb{E}[\tilde a_i] = a_i$，即倒置 Dropout 的输出在期望意义上等于原始激活值，训练阶段的期望激活值与没有 Dropout 时完全相同。$\square$

**第4题：Dropout 层在评估/推理阶段的行为**

在评估/推理阶段，Dropout 层**直接返回输入激活值，不做任何修改**：

$$
\tilde a_i^{\text{推理}} = a_i \quad \text{（不丢弃，不缩放）}
$$

具体来说：
- 丢弃掩码 $m_i$ 不再被采样（或等价地，所有 $m_i = 1$）。
- 不进行除以 $(1-p)$ 的缩放操作（因为训练阶段已经做了缩放，期望对齐）。
- 所有神经元都参与计算，输出是确定性的（无随机性）。

在代码实现中，通常通过检查 `self.training` 标志来切换行为：
- `self.training = True`（训练模式）：应用倒置 Dropout，随机丢弃并缩放。
- `self.training = False`（推理模式）：直接传递输入，相当于恒等映射。
