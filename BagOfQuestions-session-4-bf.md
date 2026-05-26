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

### 问题：训练步骤填空

在我们自己的 NumPy 神经网络实现中，一个训练步骤包括：运行前向传播，计算 softmax 交叉熵，然后以逆序遍历层列表进行反向传播。

填写 `____YOUR_CODE_HERE__N_____` 处的空白。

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

你的答案填在 `:` 之后：

- `____YOUR_CODE_HERE__1_____`:
- `____YOUR_CODE_HERE__2_____`:
- `____YOUR_CODE_HERE__3_____`:
- `____YOUR_CODE_HERE__4_____`:
- `____YOUR_CODE_HERE__5_____`:
- `____YOUR_CODE_HERE__6_____`:
- `____YOUR_CODE_HERE__7_____`:

1. 解释为什么反向传播时循环必须以逆序访问各层。
2. 解释为什么 `grad_logits` 是 `grad_output` 的正确初始值。

---

## 标准解答

**填空答案：**

- `____YOUR_CODE_HERE__1_____`: `forward`（调用前向传播函数，得到各层激活值列表）
- `____YOUR_CODE_HERE__2_____`: `[-1]`（取最后一个激活值，即最后一层的输出 logits）
- `____YOUR_CODE_HERE__3_____`: `y`（真实标签，用于计算交叉熵损失）
- `____YOUR_CODE_HERE__4_____`: `grad_logits`（损失对 logits 的梯度，作为反向传播的起点）
- `____YOUR_CODE_HERE__5_____`: `[::-1]`（逆序切片，从最后一层反向遍历到第一层）
- `____YOUR_CODE_HERE__6_____`: `backward`（调用该层的反向传播方法）
- `____YOUR_CODE_HERE__7_____`: `grad_output`（将当前梯度传入该层的 backward）

**完整填入后的代码：**

```python
def train(network, X, y):
    activations = forward(network, X)
    logits = activations[-1]

    loss, grad_logits = softmax_crossentropy_with_logits(logits, y)

    grad_output = grad_logits
    for i in range(len(network))[::-1]:
        layer = network[i]
        grad_output = layer.backward(grad_output)

    return loss
```

**第1题：为什么必须逆序遍历各层**

反向传播基于链式法则（chain rule）：

$$\frac{\partial \mathcal{L}}{\partial x_i} = \frac{\partial \mathcal{L}}{\partial x_{i+1}} \cdot \frac{\partial x_{i+1}}{\partial x_i}$$

计算第 $i$ 层的梯度，必须先知道第 $i+1$ 层的梯度。因此梯度必须从**最后一层（最靠近损失函数的层）开始**，逐层向前传播到第一层（最靠近输入的层）。如果顺序遍历，第 $i$ 层的梯度还未被计算出来，第 $i-1$ 层就无法计算，逻辑链条断裂。

**第2题：为什么 `grad_logits` 是 `grad_output` 的正确初始值**

反向传播的起点是损失函数 $\mathcal{L}$ 对最后一层输出（logits）的梯度 $\frac{\partial \mathcal{L}}{\partial \text{logits}}$。

`softmax_crossentropy_with_logits` 函数直接计算并返回了这个梯度（即 `grad_logits`）。这是整条反向传播链的"源头"——有了损失对网络最终输出的梯度，才能通过逐层的链式法则，将梯度一步步传播回每一层的权重，完成整个网络的参数更新。
