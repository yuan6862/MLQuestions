## Question: Dropout Fill-in-the-Blank

Fill in the `_____YOUR_TEXT_HERE_N_____` blanks in the following text.

In our own NumPy neural-network implementation, dropout uses inverted dropout during training:

```python
self.mask = np.random.binomial(1, 1 - p, size=input.shape) / _____YOUR_TEXT_HERE_1_____
output = input * self.mask
```

Let $p$ be the drop probability, so $1-p$ is the keep probability. Mathematically, for an activation coordinate $a_i$ and binary keep mask $m_i$,

$$
m_i \sim \operatorname{Bernoulli}(1-p),
\qquad
\tilde a_i = a_i\frac{m_i}{1-p}.
$$

If we only did

```python
mask = np.random.binomial(1, 1 - p, size=input.shape)
output = input * mask
```

then on average only a fraction `_____YOUR_TEXT_HERE_2_____` of activations would be alive, so the expected activation magnitude would shrink by a factor of `_____YOUR_TEXT_HERE_3_____`. To compensate, inverted dropout scales up the surviving activations by `_____YOUR_TEXT_HERE_4_____` during training.

Because the scaling is already done during training, we do not need special scaling during inference. When we set `self.training = _____YOUR_TEXT_HERE_5_____`, the dropout layer simply returns the raw input activations.


Your answer goes here, after the `:`:

- `_____YOUR_TEXT_HERE_1_____`:
- `_____YOUR_TEXT_HERE_2_____`:
- `_____YOUR_TEXT_HERE_3_____`:
- `_____YOUR_TEXT_HERE_4_____`:
- `_____YOUR_TEXT_HERE_5_____`:

---

## 中文翻译

### 问题：Dropout 填空题

请填写以下文本中的 `_____YOUR_TEXT_HERE_N_____` 空白处。

在我们自己基于 NumPy 实现的神经网络中，Dropout 在训练时使用倒置 Dropout（Inverted Dropout）：

```python
self.mask = np.random.binomial(1, 1 - p, size=input.shape) / _____YOUR_TEXT_HERE_1_____
output = input * self.mask
```

设 $p$ 为丢弃概率，则 $1-p$ 为保留概率。数学上，对于激活值坐标 $a_i$ 和二值保留掩码 $m_i$，

$$
m_i \sim \operatorname{Bernoulli}(1-p),
\qquad
\tilde a_i = a_i\frac{m_i}{1-p}.
$$

如果只做

```python
mask = np.random.binomial(1, 1 - p, size=input.shape)
output = input * mask
```

那么平均只有 `_____YOUR_TEXT_HERE_2_____` 的激活值处于存活状态，因此激活值的期望大小会缩小 `_____YOUR_TEXT_HERE_3_____` 倍。为了补偿这一点，倒置 Dropout 在训练时将存活的激活值放大 `_____YOUR_TEXT_HERE_4_____` 倍。

由于缩放在训练时已经完成，推理时不需要任何特殊缩放。当我们设置 `self.training = _____YOUR_TEXT_HERE_5_____` 时，Dropout 层直接返回原始输入激活值。

---

## 标准解答

**填空答案及详细解释：**

**空白 1：`1 - p`**

```python
self.mask = np.random.binomial(1, 1 - p, size=input.shape) / (1 - p)
output = input * self.mask
```

- `np.random.binomial(1, 1 - p, size=input.shape)` 生成一个与输入形状相同的二值掩码，每个元素以概率 $(1-p)$ 为 1（保留），以概率 $p$ 为 0（丢弃）。
- 除以 `(1 - p)` 是倒置 Dropout 的核心：将保留的激活值放大，使期望激活值与不使用 Dropout 时保持一致。
- 对于被丢弃的神经元（掩码值为 0），除以 $(1-p)$ 后仍为 0；对于保留的神经元（掩码值为 1），除以 $(1-p)$ 后变为 $\frac{1}{1-p} > 1$。

**空白 2：`1 - p`**

- 如果只用简单的随机掩码（不除以 $(1-p)$），每个激活值以概率 $(1-p)$ 被保留，以概率 $p$ 被置零。
- 因此，平均来说只有 $(1-p)$ 的比例（即 $1-p$ 这个分数）的激活值是"存活"（非零）的。
- 例如，若 $p = 0.5$，则平均只有 $1 - 0.5 = 0.5 = 50\%$ 的激活值存活。

**空白 3：`1 - p`**

- 如果没有补偿缩放，期望激活值为：
  $\mathbb{E}[\text{简单掩码输出}] = (1-p) \cdot a_i + p \cdot 0 = (1-p) \cdot a_i$
- 与原始激活值 $a_i$ 相比，期望值缩小了 $(1-p)$ 倍（即乘以了因子 $(1-p)$）。
- 因此，期望激活大小会**缩小 $(1-p)$ 倍**（shrink by a factor of $1-p$）。
- 例如，若 $p = 0.5$，期望激活值只有原来的 $0.5$ 倍。

**空白 4：`1 / (1 - p)`**

- 为了补偿激活值期望缩小 $(1-p)$ 倍的问题，倒置 Dropout 将存活的激活值放大 $\frac{1}{1-p}$ 倍。
- 数学验证：放大后存活激活值的期望 = $(1-p) \cdot a_i \cdot \frac{1}{1-p} = a_i$，恢复到原始期望值。
- 例如，若 $p = 0.5$，将存活激活值放大 $\frac{1}{0.5} = 2$ 倍，使期望恢复正常。

**空白 5：`False`**

```python
self.training = False  # 切换到推理/评估模式
```

- 当 `self.training = False` 时，Dropout 层处于推理/评估模式，直接返回原始输入，不进行任何丢弃或缩放操作。
- 因为训练时倒置 Dropout 已经通过除以 $(1-p)$ 补偿了期望缩减，推理时使用全部神经元的原始激活值，期望激活值与训练时完全一致，无需额外调整。
- 对应 `self.training = True` 为训练模式，执行倒置 Dropout。

**汇总答案：**

- `_____YOUR_TEXT_HERE_1_____`: `1 - p`
- `_____YOUR_TEXT_HERE_2_____`: `1 - p`
- `_____YOUR_TEXT_HERE_3_____`: `1 - p`
- `_____YOUR_TEXT_HERE_4_____`: `1 / (1 - p)`
- `_____YOUR_TEXT_HERE_5_____`: `False`

**完整代码（带中文注释）：**

```python
# 前向传播方法，input 为输入激活值，p 为丢弃概率
def forward(self, input):
    if self.training:                                          # 如果处于训练模式，则应用倒置 Dropout
        self.mask = np.random.binomial(                        # 采样二值掩码，1表示保留，0表示丢弃
            1,                                                 # n=1，即每次试验只抛一次硬币
            1 - p,                                             # 每个位置以概率(1-p)被保留
            size=input.shape                                   # 掩码形状与输入相同
        ) / (1 - p)                                            # 除以(1-p)进行倒置缩放，保持期望不变
        output = input * self.mask                             # 将输入乘以掩码，丢弃的位置输出0，保留的位置放大
    else:                                                      # 如果处于推理/评估模式
        output = input                                         # 直接返回原始输入，不做任何修改
    return output                                              # 返回输出激活值
```
