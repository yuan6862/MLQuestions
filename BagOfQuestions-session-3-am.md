## Question: DeepSeek Mini Mixture-of-Experts

A simplified DeepSeek-inspired model uses a tiny mixture-of-experts layer. The model stores several small expert networks, but for one token it may use only some of them.

There are $4$ experts. Each expert is a small two-layer network: first a dense layer from $10$ inputs to $100$ hidden units, then a dense layer from $100$ hidden units back to $10$ outputs. Each dense layer has one bias per output unit. A router chooses experts using a dense layer from $10$ inputs to $4$ expert scores, also with one bias per output score.

1. Count the parameters in the first dense layer of one expert.
2. Count the parameters in the second dense layer of one expert, then compute the total parameters in one expert.
3. Count the parameters in all $4$ experts together.
4. Count the parameters in the router and then compute the total stored trainable parameters in this mixture-of-experts layer.
5. If only $2$ of the $4$ experts are used for one token, explain why the model still stores parameters for all $4$ experts.

---

## 中文翻译

### 问题：DeepSeek 迷你混合专家模型

一个受 DeepSeek 启发的简化模型使用了一个小型混合专家（Mixture-of-Experts, MoE）层。该模型存储了若干个小型专家网络，但对于单个 token，它可能只使用其中的一部分。

模型共有 $4$ 个专家。每个专家是一个两层小网络：第一层是从 $10$ 个输入到 $100$ 个隐藏单元的全连接层，第二层是从 $100$ 个隐藏单元回到 $10$ 个输出的全连接层。每个全连接层的每个输出单元都有一个偏置。路由器（router）使用一个从 $10$ 个输入到 $4$ 个专家分数的全连接层来选择专家，每个输出分数也有一个偏置。

1. 计算单个专家第一个全连接层的参数数量。
2. 计算单个专家第二个全连接层的参数数量，然后计算单个专家的总参数量。
3. 计算所有 $4$ 个专家的总参数量。
4. 计算路由器的参数数量，然后计算该混合专家层的总存储可训练参数量。
5. 如果对于单个 token，只有 $4$ 个专家中的 $2$ 个被使用，解释为什么模型仍然存储所有 $4$ 个专家的参数。

---

## 标准解答

**第1题：单个专家第一层的参数数量**

第一层：从 10 个输入到 100 个隐藏单元

- 权重矩阵：$10 \times 100 = 1000$ 个参数
- 偏置向量：每个输出单元一个偏置，共 $100$ 个参数

$$\text{第一层参数} = 1000 + 100 = \boxed{1100}$$

**第2题：单个专家第二层及总参数量**

第二层：从 100 个隐藏单元到 10 个输出

- 权重矩阵：$100 \times 10 = 1000$ 个参数
- 偏置向量：$10$ 个参数

$$\text{第二层参数} = 1000 + 10 = \boxed{1010}$$

单个专家总参数：

$$\text{单专家参数} = 1100 + 1010 = \boxed{2110}$$

**第3题：所有 4 个专家的总参数量**

$$\text{4 个专家参数} = 4 \times 2110 = \boxed{8440}$$

**第4题：路由器参数及 MoE 层总参数**

路由器：从 10 个输入到 4 个专家分数的全连接层

- 权重矩阵：$10 \times 4 = 40$ 个参数
- 偏置向量：$4$ 个参数

$$\text{路由器参数} = 40 + 4 = \boxed{44}$$

MoE 层总参数：

$$\text{总参数} = 8440 + 44 = \boxed{8484}$$

**第5题：为什么存储所有专家的参数**

即使对单个 token 只激活 2 个专家，模型仍然需要存储全部 4 个专家的参数，原因如下：

- **不同 token 激活不同专家**：路由器对不同类型的输入 token 会选择不同的专家组合。虽然每个 token 只用 2 个专家，但整个批次（batch）中不同 token 可能分别激活不同的专家，所有专家都有机会被使用
- **训练需要所有专家**：在训练过程中，所有专家都会被不同的训练样本激活，从而通过梯度下降更新参数
- **MoE 的核心思想**：稀疏激活（每次只用部分专家）是为了**降低计算量**，而不是减少存储量。模型存储大量专家（容量大），但推理时只计算少数专家（速度快），这是 MoE 架构在"模型容量"和"计算效率"之间的精妙权衡
