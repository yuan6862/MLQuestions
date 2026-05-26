## Question: DeepSeek-Style Model Size Comparison

A team describes two tiny DeepSeek-style language-model demos. The names sound advanced, but the counting is only dense-layer parameter counting. Both models use a vocabulary of $1000$ tokens and output one score for each possible next token.

Model A uses hidden width $10$. It has one dense layer from $10$ inputs to $20$ hidden units, followed by an output dense layer from $20$ hidden units to $1000$ vocabulary scores. Model B doubles these internal sizes: one dense layer from $20$ inputs to $40$ hidden units, followed by an output dense layer from $40$ hidden units to $1000$ vocabulary scores. Every dense layer has one bias per output unit.

1. For Model A, count the parameters in the first dense layer and in the output layer.
2. For Model B, count the parameters in the first dense layer and in the output layer.
3. Compute the total counted parameters for Model A and for Model B.
4. Which part is larger in each model: the small internal dense layer or the output vocabulary layer? Explain using the numbers.

---

## 中文翻译

## 问题：DeepSeek 风格的模型规模比较

一个团队描述了两个小型的 DeepSeek 风格语言模型演示。名字听起来很高级，但计数只是全连接层参数计数。两个模型都使用 $1000$ 个词元的词汇表，并为每个可能的下一个词元输出一个分数。

模型 A 使用隐层宽度 $10$。它有一个从 $10$ 个输入到 $20$ 个隐层单元的全连接层，后跟一个从 $20$ 个隐层单元到 $1000$ 个词汇分数的输出全连接层。模型 B 将这些内部尺寸翻倍：一个从 $20$ 个输入到 $40$ 个隐层单元的全连接层，后跟一个从 $40$ 个隐层单元到 $1000$ 个词汇分数的输出全连接层。每个全连接层的每个输出单元都有一个偏置。

1. 对于模型 A，计算第一个全连接层和输出层的参数数量。
2. 对于模型 B，计算第一个全连接层和输出层的参数数量。
3. 计算模型 A 和模型 B 的总参数数量。
4. 在每个模型中，哪个部分更大：小的内部全连接层还是输出词汇层？用数字来解释。

---

## 标准解答

**参数计算公式回顾：**

全连接层 Dense($d_{\text{in}}$, $d_{\text{out}}$) 的参数数量：
$$\text{权重} + \text{偏置} = d_{\text{in}} \times d_{\text{out}} + d_{\text{out}}$$

---

### 第 1 题：模型 A 的各层参数

**模型 A 结构：** 输入(10) → 隐层(20) → 输出(1000)

**第一个全连接层**（从 10 个输入到 20 个隐层单元）：

$$\text{权重} = 10 \times 20 = 200$$
$$\text{偏置} = 20$$
$$\text{第一层合计} = 200 + 20 = \boxed{220}$$

**输出全连接层**（从 20 个隐层单元到 1000 个词汇分数）：

$$\text{权重} = 20 \times 1000 = 20{,}000$$
$$\text{偏置} = 1000$$
$$\text{输出层合计} = 20{,}000 + 1{,}000 = \boxed{21{,}000}$$

---

### 第 2 题：模型 B 的各层参数

**模型 B 结构：** 输入(20) → 隐层(40) → 输出(1000)（内部尺寸翻倍）

**第一个全连接层**（从 20 个输入到 40 个隐层单元）：

$$\text{权重} = 20 \times 40 = 800$$
$$\text{偏置} = 40$$
$$\text{第一层合计} = 800 + 40 = \boxed{840}$$

**输出全连接层**（从 40 个隐层单元到 1000 个词汇分数）：

$$\text{权重} = 40 \times 1000 = 40{,}000$$
$$\text{偏置} = 1000$$
$$\text{输出层合计} = 40{,}000 + 1{,}000 = \boxed{41{,}000}$$

---

### 第 3 题：两个模型的总参数

**模型 A 总参数：**

$$220 + 21{,}000 = \boxed{21{,}220}$$

**模型 B 总参数：**

$$840 + 41{,}000 = \boxed{41{,}840}$$

**汇总对比表：**

| 组件 | 模型 A | 模型 B |
|------|--------|--------|
| 第一全连接层 | 220 | 840 |
| 输出词汇层 | 21,000 | 41,000 |
| **总计** | **21,220** | **41,840** |

模型 B 的参数约为模型 A 的 $41{,}840 / 21{,}220 \approx 1.97$ 倍，接近翻倍。

---

### 第 4 题：哪个部分更大，以及原因

**结论：在两个模型中，输出词汇层都远大于内部全连接层。**

| 模型 | 内部全连接层 | 输出词汇层 | 倍数（输出层/内部层） |
|------|-------------|-----------|----------------------|
| 模型 A | 220 | 21,000 | 21,000 / 220 ≈ **95 倍** |
| 模型 B | 840 | 41,000 | 41,000 / 840 ≈ **49 倍** |

**原因分析：**

1. **词汇表大小是固定的瓶颈**：输出层必须为词汇表中的每一个词元（共 1000 个）产生一个独立的分数。无论内部隐层有多窄，输出层的列数始终等于词汇表大小 $V = 1000$。

2. **内部层参数增长是二次的**：内部全连接层的参数量为 $d_{\text{in}} \times d_{\text{out}} + d_{\text{out}}$。当输入/输出宽度从 10/20 翻倍为 20/40 时，参数从 220 增加到 840（约 3.8 倍），但绝对数量仍然很小。

3. **输出层参数增长是线性的（关于隐层宽度）**：输出层参数量为 $d_{\text{hidden}} \times V + V$。当隐层宽度从 20 翻倍到 40 时，参数从 21,000 增加到 41,000（约翻倍），但绝对数量已经很大。

**关键洞见：** 对于语言模型，词汇表的大小 $V$ 主导了输出层的参数量。这正是为什么实际大语言模型（词汇表约 5 万到 10 万）通常使用**输入/输出权重共享（weight tying）**技术——将输入嵌入表的转置复用为输出层权重，从而节省数十亿参数。
