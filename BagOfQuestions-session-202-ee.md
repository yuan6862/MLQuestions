## Question: Sinusoidal Positional Encoding and the Attention Pipeline

In the transformer architecture of *Attention is All You Need*, self-attention is permutation-invariant with respect to token positions: it computes the same similarity scores regardless of where tokens appear in the sequence. To preserve order information, a positional encoding vector is added to each token embedding before the first attention layer.

Let $d_{\text{model}}$ denote the embedding dimension. For a token at position $i$ (0-indexed), the standard sinusoidal positional encoding $PE_{i} \in \mathbb{R}^{d_{\text{model}}}$ is defined as follows, where $k$ indexes the sine/cosine pairs:

$$
PE_{i, 2k} = \sin\left(\frac{i}{10000^{\,2k/d_{\text{model}}}}\right)
$$

$$
PE_{i, 2k+1} = \cos\left(\frac{i}{10000^{\,2k/d_{\text{model}}}}\right)
$$

After computing the positional encodings, each token embedding $x_i$ is combined with its positional vector $p_i = PE_i$ to form the input to the attention layers.

1. For position $i = 0$, compute the values in the sine channels (even indices) and the cosine channels (odd indices). Explain why the result is the same regardless of $d_{\text{model}}$.

2. In one sentence, explain why using many different frequencies (different values of $k$) is helpful for representing position.

3. Why does this sinusoidal method not require learning extra positional parameters?

4. Write the formula that combines token embedding $x_i$ with its positional vector $p_i$ to produce the representation fed into attention.

5. If two tokens are the same word but appear at different positions, why can their combined vectors still differ?

6. After adding positional information, the next high-level step is scaled dot-product attention. Explain in simple words why injecting position information *before* attention helps the model with next-token prediction.

---

## 中文翻译

### 问题：正弦位置编码与注意力流水线

在 *Attention is All You Need* 的 Transformer 架构中，自注意力对 token 位置是置换不变的：无论 token 出现在序列的哪个位置，它计算出的相似度分数都相同。为了保留顺序信息，在进入第一个注意力层之前，需要给每个 token 嵌入向量加上一个位置编码向量。

设 $d_{\text{model}}$ 为嵌入维度。对于位置为 $i$（从 0 开始索引）的 token，标准正弦位置编码 $PE_i \in \mathbb{R}^{d_{\text{model}}}$ 定义如下，其中 $k$ 索引正弦/余弦对：

$$PE_{i,2k} = \sin\left(\frac{i}{10000^{2k/d_{\text{model}}}}\right)$$

$$PE_{i,2k+1} = \cos\left(\frac{i}{10000^{2k/d_{\text{model}}}}\right)$$

计算位置编码后，每个 token 嵌入 $x_i$ 与其位置向量 $p_i = PE_i$ 组合，形成注意力层的输入。

1. 对于位置 $i=0$，计算正弦通道（偶数索引）和余弦通道（奇数索引）的值。解释为什么无论 $d_{\text{model}}$ 取何值，结果都相同。

2. 用一句话解释：使用许多不同频率（不同的 $k$ 值）为什么有助于表示位置。

3. 为什么这种正弦方法不需要学习额外的位置参数？

4. 写出将 token 嵌入 $x_i$ 与位置向量 $p_i$ 组合以产生注意力输入表示的公式。

5. 如果两个 token 是同一个词但出现在不同位置，为什么它们组合后的向量仍然可以不同？

6. 添加位置信息后，下一个高层步骤是缩放点积注意力。用简单的话解释：为什么在注意力**之前**注入位置信息有助于模型进行下一个 token 的预测？

---

## 标准解答

**第1题：位置 $i=0$ 时的编码值**

将 $i=0$ 代入公式：

$$PE_{0,2k} = \sin\left(\frac{0}{10000^{2k/d_{\text{model}}}}\right) = \sin(0) = 0$$

$$PE_{0,2k+1} = \cos\left(\frac{0}{10000^{2k/d_{\text{model}}}}\right) = \cos(0) = 1$$

因此，位置 0 的编码结果是：所有偶数索引维度为 **0**，所有奇数索引维度为 **1**。

这与 $d_{\text{model}}$ 无关，因为分子始终为 0，$\sin(0)=0$ 和 $\cos(0)=1$ 是数学恒等式，不受分母（频率）影响。

**第2题：多频率的作用（一句话）**

不同频率的正弦/余弦波在不同"尺度"上变化，就像时钟的秒针、分针、时针各自以不同速度旋转一样，多个频率的组合能唯一标识序列中任意位置，使模型既能区分相邻位置又能感知远距离的位置关系。

**第3题：为什么不需要学习参数**

正弦/余弦函数是**确定性的数学函数**，对于任意位置 $i$ 和维度 $k$，编码值由公式直接计算得出，没有任何可训练的权重。这意味着：
- 模型无需从数据中学习位置表示
- 对于训练时未见过的序列长度，位置编码也可以直接外推计算
- 节省参数量，同时保证位置编码的确定性和可扩展性

**第4题：组合公式**

$$z_i = x_i + p_i$$

即将 token 嵌入向量与位置编码向量**逐元素相加**，得到送入注意力层的表示 $z_i$。

**第5题：同词不同位置向量仍可不同**

两个相同词的 token 嵌入 $x_i$ 相同，但位置编码 $p_i \neq p_j$（不同位置的正弦/余弦值不同），因此：

$$z_i = x_i + p_i \neq x_j + p_j = z_j \quad (\text{当} i \neq j)$$

位置编码将"这是什么词"和"这个词在哪里"两种信息叠加在同一个向量中，使得注意力机制能够区分同一个词在不同位置出现时的不同含义。

**第6题：在注意力之前注入位置信息的意义**

注意力机制通过计算 $Q$ 和 $K$ 的点积来决定哪些 token 之间互相影响。如果在计算 $Q$、$K$ 之前就将位置信息加入 token 表示，那么点积相似度就同时编码了**语义相似性**和**位置关系**，模型可以学习到"位置 $t$ 应该更多关注位置 $t-1$ 的词"这类模式，从而在预测下一个 token 时，不仅知道上下文说了什么，还知道它们的顺序——而顺序对于语言来说至关重要。
