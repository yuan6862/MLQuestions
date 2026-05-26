## Question: Causal Mask for Autoregressive Decoding

In next-token generation, each token should use only itself and earlier tokens, not future tokens. A causal mask enforces this rule inside self-attention.

1. Let $i$ denote the query index (representing the position generating the query) and $j$ denote the key index (representing the position of the token being attended to) in a sequence. State the basic mathematical relationship between $i$ and $j$ that determines whether an attention connection is causally valid.
2. Suppose a sequence has a length of $n = 4$, using 0-based indexing ($0, 1, 2, 3$). List the exact key positions $j$ that query position $i = 2$ is permitted to attend to under strict causal masking rules.
3. Explain why omitting a causal mask during training leads to target data leakage. Why does this leakage cause the model's training loss to appear exceptionally low while resulting in highly corrupted or broken generation quality during actual inference?
4. In implementation, masked positions are often set to $-\infty$ before softmax. Why does this effectively block those positions?
5. In one sentence, explain why causal masking is required even when full sequences are available during training.

---

## 中文翻译

### 问题：自回归解码的因果掩码

在下一个 token 的生成过程中，每个 token 应该只使用自身及之前的 token，而不是未来的 token。因果掩码在自注意力内部强制执行这一规则。

1. 设 $i$ 为查询索引（表示生成查询的位置），$j$ 为键索引（表示被注意到的 token 的位置）。写出决定一个注意力连接是否因果有效的 $i$ 和 $j$ 之间的基本数学关系。
2. 假设一个序列长度为 $n=4$，使用从 0 开始的索引（$0,1,2,3$）。在严格因果掩码规则下，列出查询位置 $i=2$ 被允许关注的确切键位置 $j$。
3. 解释为什么在训练时省略因果掩码会导致目标数据泄露。为什么这种泄露会使模型的训练损失看起来异常低，而在实际推理时却导致生成质量极差或完全崩溃？
4. 在实现中，被掩码的位置通常在 softmax 之前被设置为 $-\infty$。为什么这能有效地屏蔽这些位置？
5. 用一句话解释：为什么即使训练时完整序列是可用的，仍然需要因果掩码？

---

## 标准解答

**第1题：因果有效的数学关系**

注意力连接从位置 $j$ 到位置 $i$ 是因果有效的，当且仅当：

$$j \leq i$$

即键的位置必须小于或等于查询的位置。位置 $i$ 的 token 只能"看到"它自身（$j=i$）以及它之前的所有 token（$j < i$），不能看到它之后的 token（$j > i$）。

**第2题：$i=2$ 可以关注的键位置**

在 0-based 索引下，查询位置 $i=2$ 可以关注满足 $j \leq 2$ 的位置：

$$j \in \{0, 1, 2\}$$

即位置 2 可以关注位置 0、1 和 2，**不能**关注位置 3。

**第3题：省略因果掩码导致数据泄露**

**为什么会泄露：** 如果没有因果掩码，训练时位置 $i$ 的 token 可以通过注意力"看到"位置 $i+1, i+2, \ldots$ 的 token（即未来的 token）。当模型被要求预测"位置 $i$ 之后的下一个词"时，答案实际上已经作为 key/value 被直接提供给了它，模型只需"照抄"即可，无需真正学习语言规律。

**为什么训练损失很低但推理崩溃：** 
- **训练时**：模型可以利用未来信息作弊，损失极低，看起来"学得很好"
- **推理时**：生成是严格自回归的——逐个 token 生成，生成第 $i$ 个 token 时第 $i+1$ 个 token 根本不存在。模型在训练时从未真正学习过"只用过去信息预测未来"的任务，因此推理时输出完全混乱

这是训练和推理之间的**分布偏移（train-inference mismatch）**：训练条件（可见未来）与推理条件（不可见未来）根本不一致。

**第4题：将掩码位置设为 $-\infty$ 的效果**

softmax 函数为：$\text{softmax}(z_j) = \frac{e^{z_j}}{\sum_k e^{z_k}}$

当 $z_j \to -\infty$ 时，$e^{z_j} \to 0$，因此该位置在 softmax 输出中的权重趋近于 **0**。

位置 $j$ 的注意力权重为 0，则它对输出的贡献为 $0 \times V_j = \mathbf{0}$，完全被屏蔽，不影响任何计算结果。这在数值上是精确且稳定的屏蔽方式。

**第5题：训练时仍需因果掩码（一句话）**

即使训练时完整序列可用，也必须使用因果掩码，因为这样才能模拟推理时的条件（只有过去可见），确保模型真正学习到从历史预测未来的能力，而不是依赖未来信息作弊。
