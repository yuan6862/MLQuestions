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

### 问题：Dropout 填空

填写以下文本中 `_____YOUR_TEXT_HERE_N_____` 处的空白。

在我们自己的 NumPy 神经网络实现中，dropout 在训练时使用反向 dropout（inverted dropout）：

```python
self.mask = np.random.binomial(1, 1 - p, size=input.shape) / _____YOUR_TEXT_HERE_1_____
output = input * self.mask
```

设 $p$ 为丢弃概率，则 $1-p$ 为保留概率。从数学上看，对于激活坐标 $a_i$ 和二值保留掩码 $m_i$：

$$m_i \sim \text{Bernoulli}(1-p), \qquad \tilde{a}_i = a_i \frac{m_i}{1-p}$$

如果我们只做：

```python
mask = np.random.binomial(1, 1 - p, size=input.shape)
output = input * mask
```

那么平均只有 `_____YOUR_TEXT_HERE_2_____` 比例的激活值存活，因此激活值的期望幅度会缩小 `_____YOUR_TEXT_HERE_3_____` 倍。为了补偿，反向 dropout 在训练时将存活的激活值放大 `_____YOUR_TEXT_HERE_4_____` 倍。

由于缩放已在训练时完成，推理时不需要特殊缩放。当我们设置 `self.training = _____YOUR_TEXT_HERE_5_____` 时，dropout 层直接返回原始输入激活值。

你的答案填在 `:` 之后：

- `_____YOUR_TEXT_HERE_1_____`:
- `_____YOUR_TEXT_HERE_2_____`:
- `_____YOUR_TEXT_HERE_3_____`:
- `_____YOUR_TEXT_HERE_4_____`:
- `_____YOUR_TEXT_HERE_5_____`:

---

## 标准解答

**填空答案：**

- `_____YOUR_TEXT_HERE_1_____`: `1 - p`（用保留概率除以，实现反向缩放）
- `_____YOUR_TEXT_HERE_2_____`: `1 - p`（平均有 $1-p$ 比例的神经元存活）
- `_____YOUR_TEXT_HERE_3_____`: `1 - p`（期望激活幅度缩小为原来的 $1-p$ 倍）
- `_____YOUR_TEXT_HERE_4_____`: `1 / (1 - p)`（将存活激活值放大 $\frac{1}{1-p}$ 倍以补偿）
- `_____YOUR_TEXT_HERE_5_____`: `False`（推理模式下 training=False，直接返回输入）

**原理详解：**

**为什么需要缩放？**

普通 dropout（不缩放）的期望激活值：

$$\mathbb{E}[\tilde{a}_i] = \mathbb{E}[m_i \cdot a_i] = (1-p) \cdot a_i$$

激活值期望缩小为原来的 $(1-p)$ 倍。若不补偿，推理时（所有神经元全部激活）输出分布会与训练时不一致，导致预测错误。

**反向 dropout 如何解决这个问题？**

训练时将存活激活值除以 $(1-p)$，使期望值恢复原始大小：

$$\mathbb{E}\left[a_i \cdot \frac{m_i}{1-p}\right] = a_i \cdot \frac{\mathbb{E}[m_i]}{1-p} = a_i \cdot \frac{1-p}{1-p} = a_i$$

**推理时的行为：**

由于训练时已经进行了补偿缩放，推理时激活分布与训练时期望一致，因此推理时 `training=False`，dropout 层直接透传输入，不做任何随机丢弃或缩放。这与传统 dropout（训练时不缩放，推理时乘以 $1-p$）相比，反向 dropout 将缩放移到了训练阶段，使推理代码更简洁高效。
