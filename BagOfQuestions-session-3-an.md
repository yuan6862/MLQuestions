## Question: ChatGPT-Style Tiny Language Model Parameter Counting

A company uses a tiny ChatGPT-style demo to show how a language model turns words into numbers and then predicts the next word.  The vocabulary has $V=1000$ possible tokens. Each token is represented by a vector of length $d=10$.

The toy model has three trainable parts: an embedding table $E \in \mathbb{R}^{1000 \times 10}$, one hidden dense layer with weight matrix $W_h \in \mathbb{R}^{10 \times 20}$ and bias vector $b_h \in \mathbb{R}^{1 \times 20}$, and an output vocabulary layer with weight matrix $W_{out} \in \mathbb{R}^{20 \times 1000}$ and bias vector $b_{out} \in \mathbb{R}^{1 \times 1000}$.

1. Count the trainable parameters in the embedding table. Explain in one sentence what this table stores.
2. Count the weights and biases in the hidden dense layer.
3. Count the weights and biases in the output vocabulary layer.
4. Add the three counts to get the total number of trainable parameters in this toy model.
5. Explain why the output layer is large even though the hidden layer is small.

---

## 中文翻译

## 问题：ChatGPT 风格的小型语言模型参数计数

一家公司使用一个小型的 ChatGPT 风格的演示，来展示语言模型如何将单词转换为数字，然后预测下一个单词。词汇表有 $V=1000$ 个可能的词元（token）。每个词元用长度为 $d=10$ 的向量表示。

这个玩具模型有三个可训练的部分：一个嵌入表 $E \in \mathbb{R}^{1000 \times 10}$，一个包含权重矩阵 $W_h \in \mathbb{R}^{10 \times 20}$ 和偏置向量 $b_h \in \mathbb{R}^{1 \times 20}$ 的隐层全连接层，以及一个包含权重矩阵 $W_{out} \in \mathbb{R}^{20 \times 1000}$ 和偏置向量 $b_{out} \in \mathbb{R}^{1 \times 1000}$ 的输出词汇层。

1. 计算嵌入表中的可训练参数数量。用一句话解释这张表存储了什么。
2. 计算隐层全连接层中的权重数量和偏置数量。
3. 计算输出词汇层中的权重数量和偏置数量。
4. 将三个计数相加，得到这个玩具模型中可训练参数的总数。
5. 解释为什么即使隐层很小，输出层仍然很大。

---

## 标准解答

### 第 1 题：嵌入表的参数数量

**计算：**

$$|E| = V \times d = 1000 \times 10 = \boxed{10{,}000} \text{ 个参数}$$

**嵌入表存储的内容（一句话）：**

嵌入表为词汇表中的每一个词元（token）存储一个长度为 $d=10$ 的实数向量，即每行对应一个词元的数值表示（词嵌入向量），使模型可以通过词元的 ID 直接查表得到其向量表示。

---

### 第 2 题：隐层全连接层的参数

**权重矩阵 $W_h$：**

$$W_h \in \mathbb{R}^{10 \times 20} \implies \text{权重数} = 10 \times 20 = \boxed{200}$$

**偏置向量 $b_h$：**

$$b_h \in \mathbb{R}^{1 \times 20} \implies \text{偏置数} = 20$$

**隐层全连接层总参数：**

$$200 + 20 = \boxed{220} \text{ 个参数}$$

**说明：** 全连接层 Dense$(d_{\text{in}}, d_{\text{out}})$ 的参数计算公式：
- 权重：$d_{\text{in}} \times d_{\text{out}}$
- 偏置：$d_{\text{out}}$（每个输出神经元一个偏置）

---

### 第 3 题：输出词汇层的参数

**权重矩阵 $W_{out}$：**

$$W_{out} \in \mathbb{R}^{20 \times 1000} \implies \text{权重数} = 20 \times 1000 = \boxed{20{,}000}$$

**偏置向量 $b_{out}$：**

$$b_{out} \in \mathbb{R}^{1 \times 1000} \implies \text{偏置数} = 1000$$

**输出词汇层总参数：**

$$20{,}000 + 1{,}000 = \boxed{21{,}000} \text{ 个参数}$$

---

### 第 4 题：全模型可训练参数总数

| 组件 | 参数数量 |
|------|----------|
| 嵌入表 $E$ | 10,000 |
| 隐层全连接层（$W_h + b_h$） | 220 |
| 输出词汇层（$W_{out} + b_{out}$） | 21,000 |
| **总计** | **31,220** |

$$\text{总参数} = 10{,}000 + 220 + 21{,}000 = \boxed{31{,}220}$$

---

### 第 5 题：为什么输出层大，隐层却小

**输出层的大小由词汇表大小决定，与隐层宽度无关。**

具体分析：

- **隐层的作用**：将输入的 $d=10$ 维词嵌入变换到 20 维隐层表示。隐层宽度仅影响内部表示的"丰富程度"，参数量为 $10 \times 20 + 20 = 220$，非常小。

- **输出层的作用**：对词汇表中的**每一个**词元（共 1000 个）产生一个 logit 分数，以便模型预测"下一个词"是哪个。输出层必须为所有 $V=1000$ 个可能的词元各输出一个分数，因此输出矩阵的列数固定为 $V=1000$，参数量为 $20 \times 1000 + 1000 = 21{,}000$。

- **输出层参数量 ∝ 词汇表大小 × 隐层宽度**：即使把隐层宽度从 20 减小到 1，输出层仍需 $1 \times 1000 + 1000 = 2000$ 个参数；相反，即使隐层宽度很小，只要词汇表够大，输出层就会很大。

**类比：** 好比一个只有 20 人的评审团，却要对 1000 个选手各打一个分数——评审团的人数（隐层宽度）不影响打分表（输出层）的行数（词汇表大小）。

**实际意义：** 在真实的大语言模型中（如 GPT，词汇表约 50,000），输出嵌入层通常占据模型总参数的相当比例，这正是为什么许多实际设计会采用**权重共享（weight tying）**——复用输入嵌入表的转置作为输出层权重，以大幅减少参数量。
