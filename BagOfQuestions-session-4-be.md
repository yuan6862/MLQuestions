## Question: Forward Function and Stored Activations

In our own NumPy neural-network implementation, the forward helper passes a batch through each layer and stores every layer output:

```python
def forward(network, X):
    activations = []
    input = X

    for layer in network:
        input = layer.forward(input)
        activations.append(input)

    return activations
```

For the network `Dense(784, 64) -> ReLU -> Dense(64, 32) -> ReLU -> Dense(32, 10)`, suppose `X.shape == (128, 784)`.

1. Fill in a table with one row per layer showing the shape appended to `activations` after that layer.
2. Explain why the variable named `input` is reassigned after each layer. What does `activations[-1]` represent?
3. Explain why the final output is called logits rather than probabilities. Which separate function converts logits into probabilities?
4. Should this `forward(network, X)` helper update `self.weights` or `self.biases`? Explain.

---

## 中文翻译

**问题：前向函数与存储激活值**

在我们用 NumPy 从零实现的神经网络中，前向辅助函数将批次数据逐层传递并存储每层输出（见原题代码）。

对于网络 `Dense(784, 64) -> ReLU -> Dense(64, 32) -> ReLU -> Dense(32, 10)`，假设 `X.shape == (128, 784)`。

1. 填写一张表格，每层一行，显示该层后被追加到 `activations` 的形状。
2. 解释为什么每层后要重新赋值变量 `input`。`activations[-1]` 代表什么？
3. 解释为什么最终输出被称为 logits 而不是概率。哪个独立函数将 logits 转换为概率？
4. 这个 `forward(network, X)` 辅助函数是否应该更新 `self.weights` 或 `self.biases`？解释原因。

---

## 标准解答

### 第1题

**各层输出形状表：**

| 层 | 操作 | 输入形状 | 输出形状（追加到 activations） |
|---|---|---|---|
| Dense(784, 64) | $z = X \cdot W^{(1)} + b^{(1)}$ | (128, 784) | **(128, 64)** |
| ReLU | $a = \max(0, z)$ | (128, 64) | **(128, 64)** |
| Dense(64, 32) | $z = a \cdot W^{(2)} + b^{(2)}$ | (128, 64) | **(128, 32)** |
| ReLU | $a = \max(0, z)$ | (128, 32) | **(128, 32)** |
| Dense(32, 10) | $z = a \cdot W^{(3)} + b^{(3)}$ | (128, 32) | **(128, 10)** |

说明：批次大小 B=128 始终保持不变（每一行代表一个样本），只有特征维度随层而变化。

---

### 第2题

**为什么每层后重新赋值 `input`：**

`input` 变量在循环中充当"当前激活值"的游标。每次循环：
1. 当前层接受 `input`（上一层的输出）并产生新的输出
2. 新输出既被 `append` 到 `activations` 列表中（永久保存），又被重新赋值给 `input`
3. 下一次循环时，`input` 自动成为下一层的输入

这个模式实现了"将上一层的输出作为下一层的输入"的数据流，无需使用多个中间变量名（如 `a1, a2, a3...`），代码更简洁。

**`activations[-1]` 代表什么：**

`activations[-1]` 是列表的最后一个元素，即**最后一层（Dense(32,10)）的输出**，形状为 `(128, 10)`。在 MNIST 网络中，这就是 **logits**（未归一化的原始分数），也是计算损失函数的输入。

---

### 第3题

**为什么最终输出称为 logits 而非概率：**

最后一个 Dense(32,10) 层执行的是**线性变换** $z^{(3)} = a^{(2)} W^{(3)} + b^{(3)}$，输出值域为 $(-\infty, +\infty)$，没有任何约束：
- 值可以为负数
- 各分量之和不为 1
- 没有经过归一化

因此这些值**不是概率**，而是"对数几率"（log-odds）或原始得分，称为 **logits**。

**将 logits 转换为概率的函数：**

独立的 **`softmax`** 函数（或在训练中与交叉熵合并的 `softmax_crossentropy_with_logits`）负责将 logits 转换为概率：

$$
\hat{Y}_{i,k} = \frac{e^{z^{(3)}_{i,k}}}{\sum_{j=1}^{10} e^{z^{(3)}_{i,j}}}
$$

在推理时：`probs = softmax(activations[-1])`  
在训练时：`loss, grad = softmax_crossentropy_with_logits(logits, y)`（将 softmax 和交叉熵合并以获得数值稳定性）

---

### 第4题

**`forward` 函数不应更新权重或偏置：**

`forward(network, X)` 函数**不应该**更新 `self.weights` 或 `self.biases`，原因如下：

1. **职责分离**：前向传播的职责是计算并返回激活值，权重更新是反向传播（`backward`）和优化器（optimizer）的职责。两者混在一起会破坏代码的模块化设计。

2. **多次调用的语义**：`forward` 函数在推理时也会被调用（例如评估测试集准确率），此时不应更新参数。如果 `forward` 内部更新权重，每次推理都会意外地改变模型，这是严重的 bug。

3. **梯度计算尚未完成**：在前向传播时，损失函数还未计算，梯度还未确定，更新权重没有依据。权重更新需要等到反向传播计算出 $\frac{\partial L}{\partial W}$ 和 $\frac{\partial L}{\partial b}$ 之后才能进行。

4. **设计模式**：在完整的训练循环中，顺序是：`forward` → 计算损失 → `backward`（更新权重）。`forward` 只负责第一步。
