## Question: Softmax Shift Invariance and Numerical Stability

Softmax has the important property:

$$
\mathrm{softmax}(z)=\mathrm{softmax}(z+c)
$$

where the same constant $c$ is added to every logit.

1. Prove this property using the softmax formula.
2. Explain why $[2,1,0]$ and $[102,101,100]$ give the same softmax probabilities. Explain the numerical danger of applying exponential directly to logits like $[1000,999,998]$.
3. Show how subtracting the maximum transforms $[1000,999,998]$ into a safer vector.
4. Write the stable softmax formula using $z_i-\max(z)$.

---

## 中文翻译

## 问题：Softmax 的平移不变性与数值稳定性

Softmax 具有以下重要性质：

$$
\mathrm{softmax}(z)=\mathrm{softmax}(z+c)
$$

其中同一个常数 $c$ 被加到每个 logit 上。

1. 利用 softmax 公式证明这一性质。
2. 解释为什么 $[2,1,0]$ 和 $[102,101,100]$ 给出相同的 softmax 概率。解释对像 $[1000,999,998]$ 这样的 logit 直接应用指数函数的数值危险。
3. 展示减去最大值如何将 $[1000,999,998]$ 变换为更安全的向量。
4. 利用 $z_i - \max(z)$ 写出数值稳定的 softmax 公式。

---

## 标准解答

### 第 1 题：证明 Softmax 的平移不变性

**待证：** $\mathrm{softmax}(z + c) = \mathrm{softmax}(z)$

**证明：**

设 $z = [z_1, z_2, \ldots, z_K]$，对所有分量加同一常数 $c$，得到 $z + c = [z_1 + c, z_2 + c, \ldots, z_K + c]$。

计算 $\mathrm{softmax}(z + c)$ 的第 $k$ 个分量：

$$[\mathrm{softmax}(z+c)]_k = \frac{e^{z_k + c}}{\sum_{j=1}^{K} e^{z_j + c}}$$

利用指数的乘法性质 $e^{z_k + c} = e^{z_k} \cdot e^c$，分子分母同时提取公因子 $e^c$：

$$= \frac{e^{z_k} \cdot e^c}{\sum_{j=1}^{K} e^{z_j} \cdot e^c} = \frac{e^{z_k} \cdot e^c}{e^c \cdot \sum_{j=1}^{K} e^{z_j}} = \frac{e^{z_k} \cdot \cancel{e^c}}{\cancel{e^c} \cdot \sum_{j=1}^{K} e^{z_j}} = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

$$= [\mathrm{softmax}(z)]_k$$

由于对所有 $k$ 均成立，故：

$$\mathrm{softmax}(z + c) = \mathrm{softmax}(z) \qquad \blacksquare$$

---

### 第 2 题：为何两个向量给出相同概率，以及数值危险

**$[2,1,0]$ 与 $[102,101,100]$ 的关系：**

$$[102, 101, 100] = [2, 1, 0] + 100$$

即 $c = 100$，由第 1 题的平移不变性，两者的 softmax 结果完全相同：

$$\mathrm{softmax}([102, 101, 100]) = \mathrm{softmax}([2, 1, 0]) \approx [0.67, 0.24, 0.09]$$

**对 $[1000, 999, 998]$ 直接取指数的数值危险：**

计算机使用 64 位浮点数（double precision）存储实数，其最大可表示值约为 $1.8 \times 10^{308}$。

- $e^{1000} \approx 5.07 \times 10^{434}$，**远超浮点数最大值**
- 这会导致**上溢（overflow）**：计算机将其表示为 `inf`（无穷大）
- 出现 `inf` 后，$\frac{\text{inf}}{\text{inf}}$ 的结果是 `NaN`（Not a Number，非数值）
- 整个 softmax 计算崩溃，无法得到有效的概率值

```
直接计算（危险）：
e^1000 = inf  ← 溢出！
e^999  = inf  ← 溢出！
e^998  = inf  ← 溢出！
分母 = inf + inf + inf = inf
p_1 = inf / inf = NaN  ← 无效！
```

---

### 第 3 题：减去最大值的变换

最大值 $m = \max(z) = 1000$，减去最大值：

$$z - m = [1000 - 1000,\ 999 - 1000,\ 998 - 1000] = [0,\ -1,\ -2]$$

现在计算指数：

| 分量 | 原始值 | 平移后 | 指数值 |
|------|--------|--------|--------|
| $z_1$ | 1000 | 0 | $e^0 = 1.000$ |
| $z_2$ | 999 | -1 | $e^{-1} \approx 0.368$ |
| $z_3$ | 998 | -2 | $e^{-2} \approx 0.135$ |

所有指数值都在 $(0, 1]$ 范围内，**不会溢出，也不会下溢**（最大值为 1，最小值为 $e^{-2} > 0$）。

**结果：**

$$\text{分母} = 1.000 + 0.368 + 0.135 = 1.503$$

$$p_1 \approx \frac{1.000}{1.503} \approx 0.67,\quad p_2 \approx \frac{0.368}{1.503} \approx 0.24,\quad p_3 \approx \frac{0.135}{1.503} \approx 0.09$$

与原始 $[1000, 999, 998]$ 直接计算的理论结果完全一致（如果能计算的话），因为平移不变性保证了这一点。

---

### 第 4 题：数值稳定的 Softmax 公式

设 $m = \max_j z_j$（所有 logit 中的最大值），数值稳定的 softmax 公式为：

$$\boxed{p_k = \frac{e^{z_k - m}}{\sum_{j=1}^{K} e^{z_j - m}}}$$

**公式的关键性质：**

1. **数值安全**：$z_k - m \leq 0$，所以所有指数值 $e^{z_k - m} \in (0, 1]$，不会溢出
2. **最大项指数恰好为 1**：$e^{z_{\max} - m} = e^0 = 1$，分母至少为 1
3. **数学等价**：由平移不变性，与原始 softmax 结果完全相同
4. **防止下溢**：减去最大值后，非最大的分量仍可能接近 0（如 $e^{-1000}$），但这只是让它们对概率的贡献趋近于 0，不影响最大概率类别的正确计算

**实现示例（伪代码）：**

```
m = max(z)                    # 找出最大 logit
z_stable = z - m              # 所有 logit 减去最大值（平移）
exp_z = exp(z_stable)         # 计算各分量的指数（安全范围内）
p = exp_z / sum(exp_z)        # 归一化得到概率
```

这是所有深度学习框架（如 PyTorch、TensorFlow）内部实现 softmax 时采用的标准方法。
