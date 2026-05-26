## Question: Momentum

Mini-batch SGD can zig-zag in narrow valleys of the loss surface. Momentum adds a velocity term $v$ that averages gradients over time.
1. Write the momentum update formulas from memory. Explain the meaning of $g$, $v$, $\beta$, and $\eta$.
2. What happens to $v$ when gradients point in a consistent direction for many steps? What happens to $v$ when gradients alternate directions because of oscillation?
3. Explain why momentum can accelerate movement along a shallow but consistent direction. What is a common value for $\beta$?

---

## 中文翻译

**问题：动量（Momentum）**

小批量 SGD 在损失曲面的狭窄山谷中可能出现锯齿状震荡。动量（Momentum）添加一个速度项 $v$，对历史梯度进行时间上的平均。

1. 从记忆中写出动量更新公式。解释 $g$、$v$、$\beta$ 和 $\eta$ 的含义。
2. 当梯度在多个步骤中持续指向同一方向时，$v$ 会发生什么变化？当梯度因震荡而交替方向时，$v$ 会发生什么变化？
3. 解释为什么动量能加速沿浅层但一致方向的移动。$\beta$ 的常见值是多少？

---

## 标准解答

### 第1题：动量更新公式及各变量含义

**动量更新公式：**

$$v \leftarrow \beta v + (1-\beta) g$$
$$W \leftarrow W - \eta v$$

（注：部分教材使用 $v \leftarrow \beta v + g$，不带 $(1-\beta)$ 系数，两种形式均常见，本解答采用归一化形式。）

**各变量含义：**

| 符号 | 含义 |
|------|------|
| $g$ | 当前步的梯度（或小批量梯度估计），即 $g = \partial \mathcal{L} / \partial W$ |
| $v$ | 速度项（velocity），是历史梯度的指数加权移动平均，反映梯度的"累积趋势" |
| $\beta$ | 动量系数（friction hyperparameter，摩擦超参数），控制历史梯度对当前速度的贡献比重，$0 \leq \beta < 1$ |
| $\eta$ | 学习率，控制每次参数更新的步长大小 |

直观理解：$v$ 类比于物理中的速度，$\beta$ 类比于惯性/摩擦系数，$g$ 是外部施加的加速力。动量使参数"积累惯性"，能在一致方向上加速，在振荡方向上减速。

### 第2题：梯度方向一致 vs 交替方向时 $v$ 的变化

**情况一：梯度持续指向同一方向**

设梯度连续多步均为正值（如 $g_1 = g_2 = \cdots = g_k = c > 0$），则速度项 $v$ 的累积：

- $v_1 = (1-\beta) c$
- $v_2 = \beta(1-\beta)c + (1-\beta)c = (1-\beta)c(1+\beta)$
- $v_k = (1-\beta)c \cdot \frac{1-\beta^k}{1-\beta} = c(1-\beta^k)$

随着步数增加，$v$ 趋向 $c$（当 $t \to \infty$ 时），**速度项 $v$ 逐渐增大并趋于稳定**，使参数更新步长持续增大，加速朝该方向收敛（相当于有效学习率放大）。

**情况二：梯度交替变向（震荡）**

设梯度在正负之间交替：$g_1 = +c$，$g_2 = -c$，$g_3 = +c$，$\ldots$

- 正负梯度在速度项中相互抵消
- $v$ 的量级保持较小，趋向 0

**速度项 $v$ 被抑制到接近零**，参数在震荡方向上的实际移动幅度大幅减小，有效抑制了锯齿状震荡，稳定了训练过程。

### 第3题：动量加速浅层一致方向的原因及 $\beta$ 的常见值

**动量加速浅层一致方向的原因：**

在损失曲面的"峡谷"（narrow valley）中，梯度在**谷底方向**（指向最小值的方向，通常梯度较小但一致）持续指向同一方向，而在**峡谷壁方向**（垂直于谷底的方向）梯度方向不断交替（因为参数在两壁间震荡）。

动量的效果：
1. **谷底方向**：梯度方向一致 → 速度项 $v$ 持续累积 → 有效步长逐渐变大 → **加速收敛**
2. **峡谷壁方向**：梯度交替震荡 → 速度项相互抵消 → 有效步长减小 → **抑制震荡**

没有动量时，SGD 需要很小的学习率才能不在峡谷壁方向发散，导致谷底方向收敛极慢。有了动量，可以使用相对较大的学习率，同时保持沿谷底方向的高效移动。

**$\beta$ 的常见值：**

$\beta = 0.9$（即动量系数为 0.9）是最常用的默认值，表示当前速度中约 90% 来自历史积累，10% 来自当前梯度。这意味着速度项有效地记忆了大约 $\frac{1}{1-\beta} = 10$ 步的梯度信息。

其他常见取值：$\beta = 0.95$ 或 $\beta = 0.99$（更平滑，但响应更慢）。
