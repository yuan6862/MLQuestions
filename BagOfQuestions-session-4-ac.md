## Question: Numerically Stable Softmax

In our own NumPy neural-network implementation, softmax is computed using:

```python
exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
softmax_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
```

1. Why can directly computing `np.exp(logits)` be dangerous?
2. What does `np.max(logits, axis=1, keepdims=True)` compute? Why do we subtract the maximum logit separately for each row/sample?
3. Explain mathematically why subtracting the same constant from every logit in a row does not change softmax probabilities. 
4. Give an example of logits where direct exponentiation might overflow. Draw a before/after picture of a row of logits before and after subtracting the maximum.

---

## 中文翻译

**问题：数值稳定的 Softmax**

在我们用 NumPy 从零实现的神经网络中，softmax 使用如下方式计算：

```python
exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
softmax_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
```

1. 为什么直接计算 `np.exp(logits)` 是危险的？
2. `np.max(logits, axis=1, keepdims=True)` 计算的是什么？为什么要对每一行（每个样本）分别减去最大 logit？
3. 用数学方法解释：为什么从一行中的每个 logit 中减去同一个常数不会改变 softmax 的概率值？
4. 给出一个直接取指数可能发生溢出的 logits 示例。画出一行 logits 在减去最大值前后的示意图。

---

## 标准解答

### 第1题

**直接计算 `np.exp(logits)` 的危险性：**

浮点数存在上溢（overflow）和下溢（underflow）问题：

- **上溢（Overflow）**：当 logit 值非常大（例如 $z = 1000$）时，$e^{1000}$ 远超 float64 的最大值（约 $1.8 \times 10^{308}$），结果变为 `inf`（无穷大）。一旦分子或分母出现 `inf`，softmax 输出将变为 `nan`（非数字），导致整个训练过程崩溃。
- **下溢（Underflow）**：当 logit 值非常小（例如 $z = -1000$）时，$e^{-1000} \approx 0$，精度完全丢失。
- **数值不稳定**：即使单个值未溢出，大数除以大数也会损失精度，产生不可靠的梯度。

---

### 第2题

**`np.max(logits, axis=1, keepdims=True)` 的含义：**

- `axis=1` 表示沿每一行（即每个样本的所有类别得分）取最大值
- `keepdims=True` 保持输出的维度为 `(B, 1)`，便于广播到形状 `(B, K)` 的 logits 矩阵上
- 结果是一个形状为 `(B, 1)` 的矩阵，其中每行存储该样本在所有类别上的最大 logit 值

**为什么要对每行分别减去最大值：**

每个样本的 logits 范围各不相同，如果用整个批次的全局最大值来减，则无法保证每行减后的最大值为 0。**对每行分别减去本行最大值**，能确保每行中最大的指数项为 $e^0 = 1$，其余项均 $\leq 1$，从而完全避免上溢，同时保证至少一个分子不为零，避免 `0/0` 的情况。

---

### 第3题

**数学证明：减去常数不改变 softmax 结果**

设 $c$ 为任意常数（对某一行取 $c = \max_k z_k$），则：

$$
\text{softmax}(z_k - c) = \frac{e^{z_k - c}}{\sum_{j=1}^{K} e^{z_j - c}}
= \frac{e^{z_k} \cdot e^{-c}}{\sum_{j=1}^{K} e^{z_j} \cdot e^{-c}}
= \frac{e^{-c} \cdot e^{z_k}}{e^{-c} \cdot \sum_{j=1}^{K} e^{z_j}}
= \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
= \text{softmax}(z_k)
$$

因为 $e^{-c}$ 是一个公因子，在分子分母中同时出现，约分后完全消去。因此减去常数 $c$ 不改变任何类别的 softmax 概率值，但却大幅提升了数值稳定性。

---

### 第4题

**溢出示例：**

考虑如下一行 logits（对应 3 个类别）：

$$
z = [1000, \ 999, \ 998]
$$

直接计算：
- $e^{1000} = \infty$（float64 上溢）
- $e^{999} = \infty$
- $e^{998} = \infty$
- 结果：$\frac{\infty}{\infty + \infty + \infty} = \text{nan}$

**减去最大值后（稳定版）：**

$$
z' = z - \max(z) = [1000-1000, \ 999-1000, \ 998-1000] = [0, \ -1, \ -2]
$$

- $e^{0} = 1.000$
- $e^{-1} \approx 0.368$
- $e^{-2} \approx 0.135$
- softmax 结果：$[0.665, 0.245, 0.090]$（完全正常，无溢出）

**示意图：**

```
减去最大值前：
logits:  [  1000,   999,   998 ]
exp:     [  inf,    inf,   inf ]  ← 上溢！softmax = nan

减去最大值后（减去 1000）：
logits:  [     0,    -1,    -2 ]
exp:     [ 1.000, 0.368, 0.135 ]  ← 完全正常
softmax: [ 0.665, 0.245, 0.090 ]  ← 正确概率

          ←  最大值归零  →  其余值均 ≤ 0  →  指数值均 ≤ 1
```
