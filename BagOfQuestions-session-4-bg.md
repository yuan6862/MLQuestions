## Question: Training Step Fill-in-the-Blank

In our own NumPy neural-network implementation, one training step runs a forward pass, computes softmax cross-entropy, and then walks backward through the layer list in reverse order.

Fill in the `____YOUR_CODE_HERE__N_____` blanks.

```python
def train(network, X, y):
    activations = ____YOUR_CODE_HERE__1_____(network, X)
    logits = activations[____YOUR_CODE_HERE__2_____]

    loss, grad_logits = softmax_crossentropy_with_logits(logits, ____YOUR_CODE_HERE__3_____)

    grad_output = ____YOUR_CODE_HERE__4_____
    for i in range(len(network))[____YOUR_CODE_HERE__5_____]:
        layer = network[i]
        grad_output = layer.____YOUR_CODE_HERE__6_____(____YOUR_CODE_HERE__7_____)

    return loss
```

Your answer goes here, after the `:`:

- `____YOUR_CODE_HERE__1_____`:
- `____YOUR_CODE_HERE__2_____`:
- `____YOUR_CODE_HERE__3_____`:
- `____YOUR_CODE_HERE__4_____`:
- `____YOUR_CODE_HERE__5_____`:
- `____YOUR_CODE_HERE__6_____`:
- `____YOUR_CODE_HERE__7_____`:

1. Explain why the loop must visit layers in reverse order during backpropagation.
2. Explain why `grad_logits` is the correct initial value for `grad_output`.

---

## 中文翻译

**问题：训练步骤填空题**

在我们用 NumPy 从零实现的神经网络中，一个训练步骤运行前向传播，计算 softmax 交叉熵，然后以逆序遍历层列表进行反向传播。

填写 `____YOUR_CODE_HERE__N_____` 空白处。

（代码见原题）

在 `:` 后填写你的答案：

（各项见原题）

1. 解释为什么在反向传播过程中，循环必须以逆序访问各层。
2. 解释为什么 `grad_logits` 是 `grad_output` 的正确初始值。

---

## 标准解答

### 填空答案

```python
def train(network, X, y):
    # 空1：调用 forward 函数执行前向传播，返回所有层的激活值列表
    activations = forward(network, X)

    # 空2：取列表最后一个元素（索引-1）即最后一层的输出 logits
    logits = activations[-1]

    # 空3：将真实标签 y 传入损失函数，与 logits 一起计算 softmax+交叉熵
    loss, grad_logits = softmax_crossentropy_with_logits(logits, y)

    # 空4：反向传播从 logits 的梯度开始，即 grad_logits
    grad_output = grad_logits

    # 空5：以逆序遍历所有层的索引，从最后一层到第一层
    for i in range(len(network))[::-1]:
        layer = network[i]                    # 取第 i 层（从后往前）

        # 空6：调用该层的 backward 方法
        # 空7：将当前梯度传入 backward，每层返回对其输入的梯度，供前一层使用
        grad_output = layer.backward(grad_output)

    return loss
```

各填空项汇总：
- `____YOUR_CODE_HERE__1_____`: `forward`
- `____YOUR_CODE_HERE__2_____`: `-1`
- `____YOUR_CODE_HERE__3_____`: `y`
- `____YOUR_CODE_HERE__4_____`: `grad_logits`
- `____YOUR_CODE_HERE__5_____`: `[::-1]`
- `____YOUR_CODE_HERE__6_____`: `backward`
- `____YOUR_CODE_HERE__7_____`: `grad_output`

---

### 第1题

**为什么反向传播的循环必须以逆序访问各层：**

反向传播基于**链式法则**（Chain Rule）。损失函数对某一层参数的梯度，依赖于其**后面所有层**对该层输出的梯度。

以我们的 MNIST 网络为例（共 5 层，索引 0-4）：

```
前向顺序：Layer0 → Layer1 → Layer2 → Layer3 → Layer4 → loss
反向顺序：loss → Layer4.backward → Layer3.backward → Layer2.backward → Layer1.backward → Layer0.backward
```

具体原因：
- 计算 `Layer4`（Dense(32,10)）的参数梯度，只需要 `grad_logits`（来自损失函数）
- 计算 `Layer3`（ReLU）的局部梯度，需要 `Layer4.backward` 输出的 `grad_a4`
- 计算 `Layer2`（Dense(64,32)）的参数梯度，需要 `Layer3.backward` 输出的 `grad_a3`
- 依此类推...

每一层 `backward` 的输出是"该层输入端的梯度"，这正是其**前一层**（在前向顺序中更靠前的层）所需要的梯度。如果不逆序，后面的层还没有计算梯度，前面的层就无法获得正确的上游梯度信号。

**`[::-1]` 的作用：** Python 切片 `[::-1]` 将索引序列 `[0,1,2,3,4]` 反转为 `[4,3,2,1,0]`，实现从最后一层到第一层的逆序遍历。

---

### 第2题

**为什么 `grad_logits` 是 `grad_output` 的正确初始值：**

反向传播从损失函数开始，沿计算图逆向传播梯度。最靠近损失函数的层是 `Layer4`（Dense(32,10)），它的输出就是 `logits`。

`grad_output` 代表的是"损失函数对**当前层输出**的梯度"。对于 `Layer4` 而言，其输出就是 `logits`，所以 `Layer4.backward` 需要的输入梯度正是 $\frac{\partial L}{\partial \text{logits}}$，即 `grad_logits`。

`softmax_crossentropy_with_logits` 函数同时返回了：
1. `loss`：标量损失值，用于监控训练进度
2. `grad_logits`：$\frac{\partial L}{\partial \text{logits}}$，即损失函数对 logits 的梯度，形状与 `logits` 相同为 `(B, 10)`

对于 softmax + 交叉熵的组合，这个梯度有简洁的公式：

$$
\frac{\partial L}{\partial z^{(3)}} = \frac{1}{B}(\hat{Y} - Y_{\text{one-hot}})
$$

即预测概率矩阵减去真实标签的 one-hot 矩阵，再除以批次大小。这个梯度作为反向传播的"种子"，从 `Layer4` 开始逐层向前传递，最终更新所有层的参数。
