## Question: Self-Attention vs Cross-Attention

In encoder-decoder transformers (e.g. *Attention is All You Need*), both self-attention and cross-attention are used. Together they let a model represent the current target-side context while also reading useful information from source-side representations.

1. Write the common scaled dot-product attention formula.
2. In a standard Transformer self-attention layer, explicitly state where the input vectors for $Q$, $K$, and $V$ originate. 
3. In an encoder-decoder cross-attention layer, explicitly state where the input vectors for the queries $Q$ originate, and where the vectors for the keys $K$ and values $V$ originate.
4. Explain why cross-attention is crucial for traditional sequence-to-sequence tasks like machine translation. How does it allow the model to align target tokens with source tokens?
5. State whether state-of-the-art autoregressive large language models such as DeepSeek and ChatGPT utilize a decoder-only, encoder-only, or encoder-decoder architecture. Based on your answer, explain whether these models require cross-attention layers during text generation.

---

## 中文翻译

### 问题：自注意力与交叉注意力

在编码器-解码器 Transformer（例如 *Attention is All You Need*）中，自注意力和交叉注意力都被使用。它们共同让模型在表示当前目标端上下文的同时，也能从源端表示中读取有用信息。

1. 写出常用的缩放点积注意力公式。
2. 在标准 Transformer 的自注意力层中，明确说明 $Q$、$K$、$V$ 的输入向量分别来自哪里。
3. 在编码器-解码器的交叉注意力层中，明确说明查询 $Q$ 的输入向量来自哪里，键 $K$ 和值 $V$ 的向量来自哪里。
4. 解释为什么交叉注意力对于机器翻译等传统序列到序列任务至关重要。它如何让模型将目标端 token 与源端 token 对齐？
5. 说明 DeepSeek、ChatGPT 等当前最先进的自回归大语言模型使用的是纯解码器、纯编码器还是编码器-解码器架构。并据此解释这些模型在文本生成时是否需要交叉注意力层。

---

## 标准解答

**第1题：缩放点积注意力公式**

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中 $d_k$ 是键向量的维度，除以 $\sqrt{d_k}$ 是为了防止点积值过大导致 softmax 梯度消失。

**第2题：自注意力中 Q、K、V 的来源**

在自注意力层中，$Q$、$K$、$V$ **全部来自同一个输入序列**。具体来说，同一组输入向量 $X$ 分别经过三个独立的线性投影矩阵得到：

$$Q = XW_Q, \quad K = XW_K, \quad V = XW_V$$

每个 token 同时充当查询者、被查询者和信息提供者，因此称为"自"注意力——序列在关注自身。

**第3题：交叉注意力中 Q、K、V 的来源**

在编码器-解码器的交叉注意力层中：
- **Q（查询）**：来自**解码器**当前层的隐状态（即目标端的当前表示）
- **K（键）和 V（值）**：来自**编码器**最后一层的输出（即源端的上下文表示）

$$Q = H_{\text{dec}}W_Q, \quad K = H_{\text{enc}}W_K, \quad V = H_{\text{enc}}W_V$$

解码器发出查询，在编码器的记忆中检索相关信息。

**第4题：交叉注意力对机器翻译的重要性**

在机器翻译（如中译英）中，模型需要在生成每个目标词时参考源语言句子的相关部分。交叉注意力的作用机制如下：

- 解码器在生成第 $t$ 个目标 token 时，用当前解码器状态作为 $Q$，去"查询"编码器输出的 $K$
- softmax 产生一个对源端所有位置的注意力权重分布，权重高的位置表示与当前目标 token 最相关的源端位置
- 用这些权重对 $V$（编码器输出）加权求和，得到一个上下文向量，包含了"此刻应该关注源句子哪里"的信息

这个机制实现了**软对齐（soft alignment）**：不需要硬性规定哪个源词对应哪个目标词，而是让模型自动学习动态的对齐关系，灵活处理词序不同、一词对多词等复杂情况。

**第5题：现代大语言模型的架构与交叉注意力**

DeepSeek、ChatGPT（GPT系列）等当前主流的自回归大语言模型使用的是**纯解码器（decoder-only）**架构。

由于纯解码器架构**没有独立的编码器**，因此：
- 这些模型**不需要也不使用交叉注意力层**
- 模型只有带因果掩码的自注意力（causal self-attention），每个 token 只能关注它自身及之前的 token
- 输入提示（prompt）和已生成的文本被拼接在一起，作为统一序列输入，通过自注意力实现"读取输入、生成输出"的功能

交叉注意力只存在于需要处理两个独立序列（如源语言和目标语言）的编码器-解码器架构中。
