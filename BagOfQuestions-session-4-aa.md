## Question: MNIST Network Architecture and Parameter Counting

In our own Neural Network From Scratch implementation with NumPy for MNIST digit recognition, each grayscale image has shape `28 x 28` and is flattened into one row vector $x \in \mathbb{R}^{1 \times 784}$. The network architecture is:

```text
Dense(784, 64) -> ReLU -> Dense(64, 32) -> ReLU -> Dense(32, 10)
```

Use the row-vector convention: for `Dense(d_in, d_out)`, the weight matrix has shape $W \in \mathbb{R}^{d_{in} \times d_{out}}$ and the bias has shape $b \in \mathbb{R}^{1 \times d_{out}}$.

1. Draw this neural network as a schema with input layer, hidden layers, ReLU activations, logits layer, and softmax probability output. Why is the input dimension 784 for MNIST digit recognition?
2. Why is the final output dimension 10? For `Dense(784, 64)`, what is the shape of $W^{(1)}$, and how many weight parameters does it contain?
3. For `Dense(784, 64)`, what is the shape of $b^{(1)}$, and how many bias parameters does it contain? For `Dense(64, 32)`, what are the shapes of $W^{(2)}$ and $b^{(2)}$, and how many weights and biases does this layer contain?
4. For `Dense(32, 10)`, what are the shapes of $W^{(3)}$ and $b^{(3)}$, and how many weights and biases does this layer contain? How many trainable parameters are there in total? Does ReLU add trainable parameters in this implementation? Explain. In your drawing, clearly separate the logits $z^{(3)}$ from the softmax probabilities $\hat{Y}$.

---

## 中文翻译

**问题：MNIST 网络架构与参数计数**

在我们用 NumPy 从零实现的 MNIST 手写数字识别神经网络中，每张灰度图像的形状为 `28 x 28`，被展平为一个行向量 $x \in \mathbb{R}^{1 \times 784}$。网络架构为：

```text
Dense(784, 64) -> ReLU -> Dense(64, 32) -> ReLU -> Dense(32, 10)
```

采用行向量约定：对于 `Dense(d_in, d_out)`，权重矩阵形状为 $W \in \mathbb{R}^{d_{in} \times d_{out}}$，偏置形状为 $b \in \mathbb{R}^{1 \times d_{out}}$。

1. 画出该神经网络的示意图，包含输入层、隐藏层、ReLU 激活、logits 层和 softmax 概率输出。为什么 MNIST 手写数字识别的输入维度是 784？
2. 为什么最终输出维度是 10？对于 `Dense(784, 64)`，$W^{(1)}$ 的形状是什么？它包含多少个权重参数？
3. 对于 `Dense(784, 64)`，$b^{(1)}$ 的形状是什么？它包含多少个偏置参数？对于 `Dense(64, 32)`，$W^{(2)}$ 和 $b^{(2)}$ 的形状是什么？该层共有多少个权重和偏置？
4. 对于 `Dense(32, 10)`，$W^{(3)}$ 和 $b^{(3)}$ 的形状是什么？该层共有多少个权重和偏置？整个网络共有多少可训练参数？ReLU 在此实现中是否增加可训练参数？请解释。在你的示意图中，清楚地将 logits $z^{(3)}$ 与 softmax 概率 $\hat{Y}$ 区分开来。

---

## 标准解答

### 第1题

**网络架构示意图：**

```
输入层                隐藏层1          隐藏层2          输出层
x (1×784)
    │
    ▼
Dense(784,64)
 z^(1) (1×64)
    │
   ReLU
 a^(1) (1×64)
    │
    ▼
Dense(64,32)
 z^(2) (1×32)
    │
   ReLU
 a^(2) (1×32)
    │
    ▼
Dense(32,10)
 z^(3) (1×10)   ← logits（对数几率，未归一化分数）
    │
  Softmax
 Ŷ (1×10)       ← 概率输出，各元素之和为1
```

**输入维度为 784 的原因：**
MNIST 数据集中每张图像为 28×28 像素的灰度图。将二维图像展平为一维行向量时，共有 28 × 28 = **784** 个像素值，因此输入维度为 784。每个像素值（0~255 或归一化后 0~1）作为网络的一个输入特征。

---

### 第2题

**输出维度为 10 的原因：**
MNIST 数据集包含 0 到 9 共 **10 个数字类别**。网络的最后一层需要输出每个类别对应的得分（logit），故输出维度为 10。经过 softmax 后，每个输出对应该样本属于对应数字类别的概率。

**`Dense(784, 64)` 的权重形状与参数量：**
- $W^{(1)}$ 的形状：$\mathbb{R}^{784 \times 64}$（$d_{in} \times d_{out}$）
- 权重参数数量：$784 \times 64 = \mathbf{50176}$ 个

---

### 第3题

**`Dense(784, 64)` 的偏置：**
- $b^{(1)}$ 的形状：$\mathbb{R}^{1 \times 64}$
- 偏置参数数量：$64$ 个
- 第一层（Dense(784,64)）总参数：$50176 + 64 = 50240$ 个

**`Dense(64, 32)` 的权重与偏置：**
- $W^{(2)}$ 的形状：$\mathbb{R}^{64 \times 32}$，权重参数数量：$64 \times 32 = 2048$ 个
- $b^{(2)}$ 的形状：$\mathbb{R}^{1 \times 32}$，偏置参数数量：$32$ 个
- 第二层（Dense(64,32)）总参数：$2048 + 32 = 2080$ 个

---

### 第4题

**`Dense(32, 10)` 的权重与偏置：**
- $W^{(3)}$ 的形状：$\mathbb{R}^{32 \times 10}$，权重参数数量：$32 \times 10 = 320$ 个
- $b^{(3)}$ 的形状：$\mathbb{R}^{1 \times 10}$，偏置参数数量：$10$ 个
- 第三层（Dense(32,10)）总参数：$320 + 10 = 330$ 个

**全网络可训练参数总数：**

| 层 | W 参数数 | b 参数数 | 小计 |
|---|---|---|---|
| Dense(784, 64) | 50176 | 64 | 50240 |
| ReLU | 0 | 0 | 0 |
| Dense(64, 32) | 2048 | 32 | 2080 |
| ReLU | 0 | 0 | 0 |
| Dense(32, 10) | 320 | 10 | 330 |
| **合计** | | | **52650** |

**ReLU 是否增加可训练参数：**
ReLU **不增加**任何可训练参数。ReLU 是一个纯粹的逐元素操作：$\text{ReLU}(x) = \max(0, x)$。它没有需要学习的权重或偏置，只是一个固定的非线性函数变换。它的作用是引入非线性，使网络能拟合更复杂的函数，但本身无参数。

**logits 与 softmax 概率的区分：**
- $z^{(3)} \in \mathbb{R}^{1 \times 10}$：logits，即第三个 Dense 层的线性输出，值域为 $(-\infty, +\infty)$，是未归一化的原始得分
- $\hat{Y} = \text{softmax}(z^{(3)}) \in \mathbb{R}^{1 \times 10}$：概率输出，每个元素 $\in (0,1)$，且所有元素之和为 1
- 两者之间通过 softmax 函数连接：$\hat{Y}_{k} = \frac{e^{z^{(3)}_k}}{\sum_{j=1}^{10} e^{z^{(3)}_j}}$
