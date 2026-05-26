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

## 问题：DeepSeek 迷你混合专家模型

一个受 DeepSeek 启发的简化模型使用了一个小型混合专家层。模型存储了若干小型专家网络，但对于一个词元，它可能只使用其中的一部分。

共有 $4$ 个专家。每个专家是一个小型两层网络：首先是一个从 $10$ 个输入到 $100$ 个隐层单元的全连接层，然后是一个从 $100$ 个隐层单元返回到 $10$ 个输出的全连接层。每个全连接层的每个输出单元都有一个偏置。路由器使用一个从 $10$ 个输入到 $4$ 个专家分数的全连接层来选择专家，每个输出分数也有一个偏置。

1. 计算一个专家的第一个全连接层中的参数数量。
2. 计算一个专家的第二个全连接层中的参数数量，然后计算一个专家的总参数数量。
3. 计算所有 $4$ 个专家的总参数数量。
4. 计算路由器中的参数数量，然后计算这个混合专家层中总的存储可训练参数数量。
5. 如果对于一个词元只使用 $4$ 个专家中的 $2$ 个，请解释为什么模型仍然存储所有 $4$ 个专家的参数。

---

## 标准解答

**参数计算公式回顾：**

全连接层 Dense($d_{\text{in}}$, $d_{\text{out}}$) 的参数：
$$\text{总参数} = d_{\text{in}} \times d_{\text{out}} + d_{\text{out}}$$

---

### 第 1 题：一个专家的第一个全连接层参数

**第一全连接层：** Dense(10, 100)（从 10 个输入到 100 个隐层单元）

$$\text{权重} = 10 \times 100 = 1{,}000$$
$$\text{偏置} = 100$$
$$\text{第一层合计} = 1{,}000 + 100 = \boxed{1{,}100} \text{ 个参数}$$

---

### 第 2 题：一个专家的第二层参数，以及单个专家总参数

**第二全连接层：** Dense(100, 10)（从 100 个隐层单元到 10 个输出）

$$\text{权重} = 100 \times 10 = 1{,}000$$
$$\text{偏置} = 10$$
$$\text{第二层合计} = 1{,}000 + 10 = \boxed{1{,}010} \text{ 个参数}$$

**一个专家的总参数：**

$$\text{单专家总计} = 1{,}100 + 1{,}010 = \boxed{2{,}110} \text{ 个参数}$$

---

### 第 3 题：所有 4 个专家的总参数

$$\text{4 个专家总计} = 4 \times 2{,}110 = \boxed{8{,}440} \text{ 个参数}$$

各专家参数结构一致（对称设计），每个专家独立存储自己的权重，互不共享。

---

### 第 4 题：路由器参数，以及整层总参数

**路由器：** Dense(10, 4)（从 10 个输入到 4 个专家分数）

$$\text{路由器权重} = 10 \times 4 = 40$$
$$\text{路由器偏置} = 4$$
$$\text{路由器合计} = 40 + 4 = \boxed{44} \text{ 个参数}$$

**混合专家层总可训练参数：**

| 组件 | 参数数量 |
|------|----------|
| 专家 1 | 2,110 |
| 专家 2 | 2,110 |
| 专家 3 | 2,110 |
| 专家 4 | 2,110 |
| 路由器 | 44 |
| **总计** | **8,484** |

$$\text{层总参数} = 8{,}440 + 44 = \boxed{8{,}484} \text{ 个参数}$$

---

### 第 5 题：只使用 2 个专家，为何仍需存储全部 4 个

**即使每次只激活部分专家，模型仍必须存储所有专家的参数，原因如下：**

**1. 路由器按词元动态选择专家**

路由器对每个词元独立计算 4 个专家分数，然后选择得分最高的 2 个专家处理当前词元。对于不同的词元（不同的输入），路由器可能选择不同的专家组合：

- 词元 A → 选择专家 1 和专家 3
- 词元 B → 选择专家 2 和专家 4
- 词元 C → 选择专家 1 和专家 2

因此，**所有 4 个专家在整个数据集上都可能被激活**，必须全部存储。

**2. 训练需要所有专家的梯度**

训练时，即使某个专家本次没有被选中，其参数仍可能通过路由器的梯度间接更新。而在梯度流过的批次中，每个专家都会被某些词元选中并更新权重。若只存储当前激活的专家，未被选中的专家将永远得不到更新，训练无法收敛。

**3. 稀疏激活节省的是计算量，而非存储量**

MoE（Mixture of Experts，混合专家）的核心优势在于：
- **存储：** 模型拥有大量总参数（本例 8,484 个），以存储多样化的专家知识
- **计算：** 推理时每个词元只激活部分专家（本例 2/4），大幅减少计算量（FLOPs）

这实现了"参数多但计算量不成比例增加"的权衡。

**类比：** 好比一家公司有 4 位专家顾问，但每次会议只邀请其中 2 人参加——公司仍然需要雇佣（存储）全部 4 位，因为不同的问题需要不同的专家组合，而且下次会议可能选不同的人。节省的是会议时间（计算量），而不是员工人数（参数量）。

**实际意义：** 真实的 DeepSeek-V3 模型共有 671B 参数，但每个词元只激活约 37B 参数（约 5.5%），实现了"存储大、计算省"的高效平衡。
