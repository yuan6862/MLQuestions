## Question: Softmax Calculation and Probability Interpretation

Consider a three-class neural network classifier that outputs a logit vector $z = [z_1, z_2, z_3] = [2, 1, 0]$ for a given input example.

1. Write the general mathematical formula for the softmax function used to calculate the predicted probability $p_k$ for a specific class $k$.
2. Using the approximations $e^2 \approx 7.39$, $e^1 \approx 2.72$, and $e^0 = 1.00$, compute the numeric value of the normalization denominator (the sum of the exponentials).
3. Compute the three final softmax probabilities $[p_1, p_2, p_3]$ rounded to two decimal places. Verify that your calculated probabilities sum exactly to $1.00$.
4. Determine which class index is selected by an `argmax` operation over the probabilities. Sketch two simple side-by-side bar charts: one displaying the raw logit scores $z$, and the other displaying the resulting probabilities $p$.
5. Suppose a different input example yields a shifted logit vector $z_{\mathrm{new}} = [102, 101, 100]$. State the resulting probability vector $p_{\mathrm{new}}$ without performing explicit exponentiation. Use this scenario to explain why the softmax function depends entirely on the relative differences between logit values rather than their absolute magnitudes.

---

## 中文翻译

## 问题：Softmax 计算与概率解释

考虑一个三类神经网络分类器，对某个给定输入样本输出 logit 向量 $z = [z_1, z_2, z_3] = [2, 1, 0]$。

1. 写出 softmax 函数用于计算类别 $k$ 的预测概率 $p_k$ 的一般数学公式。
2. 利用近似值 $e^2 \approx 7.39$、$e^1 \approx 2.72$、$e^0 = 1.00$，计算归一化分母（即所有指数值之和）的数值。
3. 计算三个最终的 softmax 概率 $[p_1, p_2, p_3]$，结果保留两位小数。验证你计算的概率之和恰好等于 $1.00$。
4. 确定对概率向量做 `argmax` 操作后选出的类别索引。草绘两个并排的简单柱状图：一个展示原始 logit 分数 $z$，另一个展示得到的概率 $p$。
5. 假设另一个输入样本产生了平移后的 logit 向量 $z_{\mathrm{new}} = [102, 101, 100]$。不进行显式的指数运算，直接写出结果概率向量 $p_{\mathrm{new}}$。利用这个场景解释为什么 softmax 函数完全依赖于 logit 值之间的相对差，而不是它们的绝对大小。

---

## 标准解答

### 第 1 题：Softmax 公式

对于 $K$ 类分类问题，给定 logit 向量 $z = [z_1, z_2, \ldots, z_K]$，类别 $k$ 的 softmax 概率为：

$$p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

其中：
- 分子 $e^{z_k}$：对第 $k$ 个 logit 取指数
- 分母 $\sum_{j=1}^{K} e^{z_j}$：对所有类别的 logit 取指数后求和（归一化因子）

**性质保证：**
- 每个 $p_k > 0$（指数函数值恒正）
- $\sum_{k=1}^{K} p_k = 1$（分子之和等于分母）

因此 softmax 输出是一个合法的概率分布。

---

### 第 2 题：计算归一化分母

已知 $z = [2, 1, 0]$，利用给定近似值：

$$e^{z_1} = e^2 \approx 7.39$$
$$e^{z_2} = e^1 \approx 2.72$$
$$e^{z_3} = e^0 = 1.00$$

归一化分母（所有指数之和）：

$$\sum_{j=1}^{3} e^{z_j} = 7.39 + 2.72 + 1.00 = \boxed{11.11}$$

---

### 第 3 题：计算三个 softmax 概率

$$p_1 = \frac{e^{z_1}}{\text{分母}} = \frac{7.39}{11.11} \approx 0.665 \approx \mathbf{0.67}$$

$$p_2 = \frac{e^{z_2}}{\text{分母}} = \frac{2.72}{11.11} \approx 0.245 \approx \mathbf{0.24}$$

$$p_3 = \frac{e^{z_3}}{\text{分母}} = \frac{1.00}{11.11} \approx 0.090 \approx \mathbf{0.09}$$

**验证求和：**
$$p_1 + p_2 + p_3 = 0.67 + 0.24 + 0.09 = 1.00 \checkmark$$

结果概率向量：$p \approx [0.67,\ 0.24,\ 0.09]$

---

### 第 4 题：argmax 与柱状图

**argmax 操作：**

$$\arg\max_k\, p_k = \arg\max_k\, [0.67,\ 0.24,\ 0.09] = 1$$

即选出**类别 1**（索引为 1，logit 最大的类别）。

注意：对概率做 argmax 等价于对 logit 做 argmax，因为 softmax 是单调递增的。

**柱状图（文字版）：**

```
原始 Logit 分数 z              Softmax 概率 p
   |                              |
 2 |████                        0.67 |████████████████
   |                              |
 1 |██                          0.24 |██████
   |                              |
 0 |█                           0.09 |██
   +--+--+--                      +--+--+--
      1  2  3  类别                   1  2  3  类别
```

**观察：**
- logit 之间的差值被指数函数放大，导致概率分布更加集中
- 最大 logit 对应最大概率，argmax 结果不变

---

### 第 5 题：平移不变性与相对差的重要性

**直接给出答案：**

$$p_{\mathrm{new}} = [0.67,\ 0.24,\ 0.09]$$

（与 $z = [2, 1, 0]$ 的结果完全相同）

**理论解释：**

新的 logit 向量 $z_{\mathrm{new}} = [102, 101, 100]$ 可以改写为 $z + 100 = [2, 1, 0] + 100$。

代入 softmax 公式：

$$p_k^{\mathrm{new}} = \frac{e^{z_k + 100}}{\sum_j e^{z_j + 100}} = \frac{e^{z_k} \cdot e^{100}}{\sum_j e^{z_j} \cdot e^{100}} = \frac{e^{z_k} \cdot \cancel{e^{100}}}{\sum_j e^{z_j} \cdot \cancel{e^{100}}} = \frac{e^{z_k}}{\sum_j e^{z_j}} = p_k$$

公共因子 $e^{100}$ 在分子分母中约分消去，概率完全不变。

**关键结论：** Softmax 只依赖于各 logit 之间的**相对差值**，而非绝对数值。
- $z = [2, 1, 0]$ 的差值：$z_1 - z_2 = 1$，$z_2 - z_3 = 1$
- $z_{\mathrm{new}} = [102, 101, 100]$ 的差值：$z_1 - z_2 = 1$，$z_2 - z_3 = 1$
- 两者差值完全相同，因此 softmax 结果相同。

**实际意义（数值稳定性）：** 直接计算 $e^{102}$ 会导致浮点数溢出（overflow），而利用平移不变性，减去最大值 100 后计算 $e^2, e^1, e^0$，数值安全且结果不变。这就是数值稳定 softmax 的基础。
