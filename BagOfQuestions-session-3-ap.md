## Question: ChatGPT Vocabulary Table and Shared Weights

In a simplified ChatGPT-like next-token predictor, the vocabulary has $V=1000$ possible tokens and each token vector has length $d=10$. The model has an embedding table $E \in \mathbb{R}^{1000 \times 10}$ that turns token IDs into vectors.

At the end, the model needs one logit for each possible next token. One design uses a separate output matrix $W_{out} \in \mathbb{R}^{10 \times 1000}$ and an output bias $b_{out} \in \mathbb{R}^{1 \times 1000}$. Another design reuses the embedding table as the output matrix, so there is no separate $W_{out}$, but the output bias is still trainable.

1. Count the parameters in the embedding table $E$.
2. Count the parameters in the separate output matrix $W_{out}$ and output bias $b_{out}$.
3. If the model reuses the embedding table and keeps only the output bias as extra output parameters, how many output-side parameters remain?
4. How many parameters are saved by reusing the embedding table instead of storing a separate $W_{out}$?
5. Explain why the model needs $1000$ output logits when the vocabulary has $1000$ tokens.

---

## 中文翻译

## 问题：ChatGPT 词汇表和权重共享

在一个简化的 ChatGPT 风格下一个词元预测器中，词汇表有 $V=1000$ 个可能的词元，每个词元向量的长度为 $d=10$。模型有一个嵌入表 $E \in \mathbb{R}^{1000 \times 10}$，将词元 ID 转换为向量。

在最后，模型需要为每个可能的下一个词元生成一个 logit。一种设计使用单独的输出矩阵 $W_{out} \in \mathbb{R}^{10 \times 1000}$ 和输出偏置 $b_{out} \in \mathbb{R}^{1 \times 1000}$。另一种设计复用嵌入表作为输出矩阵，因此没有单独的 $W_{out}$，但输出偏置仍然是可训练的。

1. 计算嵌入表 $E$ 中的参数数量。
2. 计算单独输出矩阵 $W_{out}$ 和输出偏置 $b_{out}$ 中的参数数量。
3. 如果模型复用嵌入表，并且只保留输出偏置作为额外的输出参数，剩余的输出侧参数有多少？
4. 通过复用嵌入表而不是存储单独的 $W_{out}$，可以节省多少参数？
5. 解释为什么当词汇表有 1000 个词元时，模型需要 1000 个输出 logit。

---

## 标准解答

### 第 1 题：嵌入表 $E$ 的参数数量

$$|E| = V \times d = 1000 \times 10 = \boxed{10{,}000} \text{ 个参数}$$

**说明：** 嵌入表 $E \in \mathbb{R}^{1000 \times 10}$ 有 1000 行（每行对应一个词元的嵌入向量）和 10 列（嵌入向量的维度）。总参数数等于矩阵中所有元素的数量，即 $1000 \times 10 = 10{,}000$。

---

### 第 2 题：单独输出矩阵和偏置的参数数量

**输出矩阵 $W_{out}$：**

$$|W_{out}| = d \times V = 10 \times 1000 = \boxed{10{,}000} \text{ 个参数}$$

$W_{out} \in \mathbb{R}^{10 \times 1000}$：将 10 维隐层表示映射到 1000 维 logit 向量。

**输出偏置 $b_{out}$：**

$$|b_{out}| = V = 1000 \text{ 个参数}$$

$b_{out} \in \mathbb{R}^{1 \times 1000}$：每个输出 logit 各有一个偏置项。

**两者合计：**

$$10{,}000 + 1{,}000 = \boxed{11{,}000} \text{ 个参数}$$

---

### 第 3 题：复用嵌入表时剩余的输出侧参数

当模型复用嵌入表 $E$ 作为输出矩阵（"权重共享"或"tied weights"），没有单独的 $W_{out}$，只保留输出偏置 $b_{out}$：

$$\text{剩余输出侧参数} = |b_{out}| = \boxed{1{,}000} \text{ 个参数}$$

**工作原理：** 复用时，输出 logit 的计算为：

$$z_{out} = h \cdot E^\top + b_{out}$$

其中 $h \in \mathbb{R}^{1 \times 10}$ 是最终隐层表示，$E^\top \in \mathbb{R}^{10 \times 1000}$ 是嵌入表的转置，充当输出矩阵的角色。这要求嵌入维度 $d$ 与隐层输出维度相同（此例中均为 10），满足矩阵乘法的维度匹配要求。

---

### 第 4 题：节省的参数数量

| 设计方案 | 输出侧参数 |
|----------|-----------|
| 方案一：单独 $W_{out} + b_{out}$ | $10{,}000 + 1{,}000 = 11{,}000$ |
| 方案二：复用 $E$，只保留 $b_{out}$ | $1{,}000$ |
| **节省数量** | $10{,}000$ |

$$\text{节省参数} = |W_{out}| = 10 \times 1000 = \boxed{10{,}000} \text{ 个参数}$$

节省的参数恰好等于整个嵌入表的大小（$10{,}000$），相当于减少了 $10{,}000 / (10{,}000 + 11{,}000) \approx 48\%$ 的嵌入相关参数，节省幅度非常显著。

**在实际模型中的意义：** GPT-2 使用的词汇表大小约为 50,257，嵌入维度约为 768，嵌入表约有 $50{,}257 \times 768 \approx 3{,}860$ 万个参数。采用权重共享可节省同样数量的输出矩阵参数，这在大型模型中是非常重要的。

---

### 第 5 题：为何需要 1000 个输出 logit

**根本原因：预测"下一个词元"是一个 1000 类分类问题。**

详细解释：

1. **预测任务的本质**：语言模型的目标是在看到当前序列后，预测"最可能的下一个词元"。词汇表中共有 1000 个可能的词元，模型必须对每一个词元评估"它成为下一个词元的可能性有多大"。

2. **每个 logit 对应一个类别**：第 $k$ 个 logit $z_k$ 表示词汇表中第 $k$ 个词元成为下一个词元的原始得分（未归一化）。若 logit 数量少于词汇表大小，则有些词元永远无法被预测；若多于词汇表大小，则多余的输出没有对应词元，浪费参数。

3. **Softmax 需要完整的 logit 向量**：对所有 1000 个 logit 施加 softmax 得到一个 1000 维的概率分布：
$$p_k = \frac{e^{z_k}}{\sum_{j=1}^{1000} e^{z_j}}, \quad k = 1, \ldots, 1000$$
这 1000 个概率之和为 1，代表模型对"下一个词元"的完整概率分布，可以用于采样生成文本或计算交叉熵损失。

4. **与词汇表大小严格对应**：logit 的数量必须**精确等于**词汇表大小 $V$，这是一个设计约束，不是偶然巧合。如果将词汇表扩大到 5000 个词元，输出层就必须输出 5000 个 logit。

**简单类比：** 好比猜测下一张扑克牌是哪张——如果有 52 种可能（52 张牌），就需要 52 个概率值来描述完整的预测分布，不多不少。
