## Question: One-Hot Labels for Multiclass Classification

A digit classifier has $K=10$ possible classes: digits $0$ through $9$. Under the row-vector convention, the model outputs logits $z \in \mathbb{R}^{1 \times 10}$ and softmax probabilities $\hat{y} \in \mathbb{R}^{1 \times 10}$.

1. Explain why the output layer needs 10 logits. If the true digit is $3$, describe the one-hot target vector $y \in \mathbb{R}^{1 \times 10}$.
2. Write the multiclass cross-entropy loss $\ell = -\sum_{k=1}^{K} y_k\log\hat{y}_k$ and explain why the one-hot label makes it become $\ell=-\log\hat{y}_c$ for the correct class $c$.
3. If the correct class probability is $\hat{y}_c=0.8$, compute the loss approximately using $\log 0.8 \approx -0.223$.
4. Draw a diagram connecting logits, softmax probabilities, one-hot label, and cross-entropy loss.

---

## 中文翻译

## 问题：多分类中的独热标签

一个数字分类器有 $K=10$ 个可能的类别：数字 $0$ 到 $9$。在行向量约定下，模型输出 logits $z \in \mathbb{R}^{1 \times 10}$ 和 softmax 概率 $\hat{y} \in \mathbb{R}^{1 \times 10}$。

1. 解释为什么输出层需要 10 个 logit。如果真实数字是 $3$，描述独热目标向量 $y \in \mathbb{R}^{1 \times 10}$。
2. 写出多类交叉熵损失 $\ell = -\sum_{k=1}^{K} y_k\log\hat{y}_k$，并解释为什么独热标签使其简化为 $\ell=-\log\hat{y}_c$（$c$ 为正确类别）。
3. 如果正确类别的概率为 $\hat{y}_c=0.8$，利用 $\log 0.8 \approx -0.223$ 近似计算损失。
4. 画一个连接 logits、softmax 概率、独热标签和交叉熵损失的示意图。

---

## 标准解答

### 第 1 题：为何需要 10 个 logit，以及真实数字为 3 的独热向量

**为何需要 10 个 logit：**

输出层需要为**每一个可能的类别**输出一个独立的分数（logit）。对于 10 类问题（数字 0 到 9），模型必须同时评估"当前输入最像哪个数字"，所以需要 10 个 logit，每个 logit 对应一个类别：

$$z = [z_0, z_1, z_2, z_3, z_4, z_5, z_6, z_7, z_8, z_9] \in \mathbb{R}^{1 \times 10}$$

其中 $z_k$ 表示"输入属于类别 $k$ 的原始得分"（未归一化）。经过 softmax 后，10 个概率之和为 1，表示分类器对每个类别的置信度。

**真实数字为 3 的独热目标向量：**

独热向量在正确类别（索引 3，对应数字"3"）处为 1，其余均为 0：

$$y = [\underbrace{0}_{0}, \underbrace{0}_{1}, \underbrace{0}_{2}, \underbrace{1}_{3}, \underbrace{0}_{4}, \underbrace{0}_{5}, \underbrace{0}_{6}, \underbrace{0}_{7}, \underbrace{0}_{8}, \underbrace{0}_{9}]$$

即：
- $y_3 = 1$（真实类别为数字 3）
- $y_k = 0$，对所有 $k \neq 3$

**注意：** 这里使用了从 0 开始的索引，数字"3"对应索引 3（第 4 个位置）。

---

### 第 2 题：多类交叉熵损失及其化简

**完整的多类交叉熵损失公式：**

$$\ell = -\sum_{k=1}^{K} y_k \log \hat{y}_k = -\sum_{k=0}^{9} y_k \log \hat{y}_k$$

（上式使用从 1 到 $K$ 的索引，与题目一致；实际数字分类器通常从 0 到 9 索引）

**化简过程（利用独热标签的稀疏性）：**

由于 $y$ 是独热向量，其中只有正确类别 $c$ 对应的分量 $y_c = 1$，其余所有 $y_k = 0$（$k \neq c$）。

展开求和：

$$\ell = -\left[\underbrace{y_0 \log \hat{y}_0}_{= 0} + \underbrace{y_1 \log \hat{y}_1}_{= 0} + \cdots + \underbrace{y_c \log \hat{y}_c}_{= 1 \cdot \log \hat{y}_c} + \cdots + \underbrace{y_9 \log \hat{y}_9}_{= 0}\right]$$

所有 $y_k = 0$ 的项乘以对数后为 0，只剩下正确类别项：

$$\ell = -y_c \log \hat{y}_c = -1 \cdot \log \hat{y}_c = \boxed{-\log \hat{y}_c}$$

**直觉：** 交叉熵损失只关心**正确类别的预测概率** $\hat{y}_c$：
- 若 $\hat{y}_c \to 1$（模型非常确信正确类别），则 $\ell = -\log(1) = 0$（无损失）
- 若 $\hat{y}_c \to 0$（模型完全错误），则 $\ell = -\log(0) \to +\infty$（损失无穷大）

---

### 第 3 题：计算具体损失值

已知正确类别的预测概率 $\hat{y}_c = 0.8$，利用 $\log 0.8 \approx -0.223$：

$$\ell = -\log \hat{y}_c = -\log(0.8) \approx -(-0.223) = \boxed{0.223}$$

**解读：**
- 模型以 80% 的置信度预测了正确的类别，这是相当好的预测
- 损失 $0.223$ 较小（完美预测时损失为 0）
- 若模型以 50% 置信度预测正确类别（随机猜测水平），损失约为 $-\log(0.5) \approx 0.693$
- 若模型以 10% 置信度预测正确类别（几乎猜错），损失约为 $-\log(0.1) \approx 2.303$

---

### 第 4 题：计算流程图

以下是从输入到损失的完整计算链示意图（数字分类，真实类别为 3）：

```
输入图像
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  神经网络主体（多层隐层 + 权重 W, 偏置 b）           │
└─────────────────────────────────────────────────────┘
    │
    ▼ 最后一个隐层的表示 a^(L-1)  ∈ ℝ^(1×d)
    │
    ▼  z^(L) = a^(L-1) W^(L) + b^(L)
┌─────────────────────────────────────────────────────┐
│  Logits（原始分数）                                   │
│  z = [z_0, z_1, z_2, z_3, z_4, z_5, z_6, z_7, z_8, z_9]  ∈ ℝ^(1×10)   │
│  例如: [-1.2, 0.3, 0.5, 2.8, -0.7, 0.1, -0.4, 0.2, 0.6, -0.3]        │
└─────────────────────────────────────────────────────┘
    │
    ▼  p_k = e^(z_k) / Σ_j e^(z_j)（Softmax）
┌─────────────────────────────────────────────────────┐
│  Softmax 概率（预测分布）                             │
│  ŷ = [p_0, p_1, p_2, p_3, p_4, p_5, p_6, p_7, p_8, p_9]  ∈ ℝ^(1×10)  │
│  例如: [0.01, 0.04, 0.05, 0.80, 0.02, 0.03, 0.02, 0.01, 0.01, 0.01]   │
│  性质: 每项 > 0，总和 = 1                            │
└─────────────────────────────────────────────────────┘
    │                           ▲
    ▼                           │  比较
┌────────────────┐         ┌────────────────────────────────────────────┐
│ 独热目标标签    │         │ 真实标签: 数字 "3"                          │
│ y = [0,0,0,1,  │         │ y_3 = 1，其余 y_k = 0                      │
│  0,0,0,0,0,0]  │         └────────────────────────────────────────────┘
└────────────────┘
    │
    ▼  ℓ = -Σ_k y_k log(ŷ_k) = -log(ŷ_3)
┌─────────────────────────────────────────────────────┐
│  交叉熵损失                                          │
│  ℓ = -log(p_3) = -log(0.80) ≈ 0.223                │
│                                                      │
│  （仅正确类别 c=3 的概率参与损失计算）                │
└─────────────────────────────────────────────────────┘
    │
    ▼  反向传播（Backpropagation）
  更新网络权重 W, b
```

**关键要点总结：**
1. 10 个 logit → 经过 softmax → 10 个概率（代表模型对每个数字类别的置信度）
2. 独热标签将 10 个概率的比较简化为只看正确类别的概率 $p_c$
3. 交叉熵 $-\log p_c$ 惩罚低置信度的正确预测，鼓励模型提高正确类别的概率
