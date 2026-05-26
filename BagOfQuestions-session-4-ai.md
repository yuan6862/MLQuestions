## Question: The Layer Interface

In our own NumPy neural-network implementation, all layers follow a simple interface:

```python
class Layer:
    def forward(self, input):
        return input

    def backward(self, grad_output):
        return grad_output
```

The MNIST network is `Dense(784, 64) -> ReLU -> Dense(64, 32) -> ReLU -> Dense(32, 10)`.

1. Explain why every layer needs a `forward` method and a `backward` method, even though only dense layers have trainable parameters.
2. Identify which layers in the MNIST network store trainable parameters and which layers only transform activations or gradients.
3. Draw a sequence diagram for `forward(network, X)` from the first dense layer to the final logits. Then draw the reverse order used during training.
4. Explain how the shared interface makes it possible for the training loop to call `layer.backward(grad_output)` without special-case code for each layer type.

---

## 中文翻译

**问题：层接口**

在我们用 NumPy 从零实现的神经网络中，所有层遵循一个简单接口（见原题代码）。

MNIST 网络为 `Dense(784, 64) -> ReLU -> Dense(64, 32) -> ReLU -> Dense(32, 10)`。

1. 解释为什么每个层都需要 `forward` 方法和 `backward` 方法，即使只有全连接层有可训练参数。
2. 指出 MNIST 网络中哪些层存储可训练参数，哪些层只变换激活值或梯度。
3. 画出从第一个全连接层到最终 logits 的 `forward(network, X)` 的序列图。然后画出训练时使用的逆序顺序。
4. 解释共享接口如何使训练循环能够调用 `layer.backward(grad_output)` 而无需针对每种层类型编写特殊情况代码。

---

## 标准解答

### 第1题

**每个层都需要 `forward` 和 `backward` 方法的原因：**

**`forward` 方法：** 前向传播时，数据从输入层流向输出层，每一层对数据做某种变换（线性变换、激活函数等）。每个层都必须参与这个数据流，即使 ReLU 只是一个简单的逐元素操作。

**`backward` 方法：** 反向传播遵循**链式法则**。损失函数对某一层输入的梯度，等于损失函数对该层输出的梯度（来自后面的层）乘以该层输出对输入的局部导数。即使 ReLU 没有参数，它依然是计算图的一个节点：

$$
\frac{\partial L}{\partial \text{input}} = \frac{\partial L}{\partial \text{output}} \cdot \frac{\partial \text{output}}{\partial \text{input}}
$$

没有 `backward` 方法，梯度信号就会在该层中断，前面所有层（包括有参数的全连接层）都将无法接收到梯度，无法更新权重。

---

### 第2题

**各层分类：**

| 层 | 是否有可训练参数 | 存储内容 |
|---|---|---|
| Dense(784, 64) | **有** | $W^{(1)}$（784×64），$b^{(1)}$（1×64） |
| ReLU | 无 | 只存储 `self.input` 用于计算局部导数掩码 |
| Dense(64, 32) | **有** | $W^{(2)}$（64×32），$b^{(2)}$（1×32） |
| ReLU | 无 | 只存储 `self.input` 用于计算局部导数掩码 |
| Dense(32, 10) | **有** | $W^{(3)}$（32×10），$b^{(3)}$（1×10） |

总结：Dense 层存储可训练参数（权重和偏置）；ReLU 层只临时存储前向输入用于反向传播，不存储参数。

---

### 第3题

**前向传播序列图：**

```
输入 X (B, 784)
    │
    ▼  layer[0].forward(X)
Dense(784,64) ─────────────────→ a1 (B, 64)
    │ 存储 self.input=X
    ▼  layer[1].forward(a1)
ReLU          ─────────────────→ a2 (B, 64)
    │ 存储 self.input=a1
    ▼  layer[2].forward(a2)
Dense(64,32)  ─────────────────→ a3 (B, 32)
    │ 存储 self.input=a2
    ▼  layer[3].forward(a3)
ReLU          ─────────────────→ a4 (B, 32)
    │ 存储 self.input=a3
    ▼  layer[4].forward(a4)
Dense(32,10)  ─────────────────→ logits (B, 10)
    │ 存储 self.input=a4

返回 activations = [a1, a2, a3, a4, logits]
```

**反向传播序列图（逆序）：**

```
grad_logits (B, 10)  ← 来自 softmax_crossentropy 的梯度
    │
    ▼  layer[4].backward(grad_logits)
Dense(32,10)  ← 更新 W^(3), b^(3)；传出 grad_a4 (B, 32)
    │
    ▼  layer[3].backward(grad_a4)
ReLU          ← 无参数更新；传出 grad_a3 (B, 32)
    │
    ▼  layer[2].backward(grad_a3)
Dense(64,32)  ← 更新 W^(2), b^(2)；传出 grad_a2 (B, 64)
    │
    ▼  layer[1].backward(grad_a2)
ReLU          ← 无参数更新；传出 grad_a1 (B, 64)
    │
    ▼  layer[0].backward(grad_a1)
Dense(784,64) ← 更新 W^(1), b^(1)；传出 grad_X（可丢弃）
```

---

### 第4题

**共享接口使训练循环无需特殊情况代码：**

由于所有层——无论是 Dense 还是 ReLU——都实现了相同的接口（`forward` 和 `backward`），训练循环可以用统一的方式处理所有层：

```python
# 前向传播：统一调用 forward
for layer in network:
    input = layer.forward(input)

# 反向传播：统一调用 backward（逆序）
grad = grad_logits
for layer in reversed(network):
    grad = layer.backward(grad)
```

这体现了面向对象编程的**多态性（Polymorphism）**：

- 训练循环不需要知道当前层是 Dense 还是 ReLU，只调用 `layer.backward(grad_output)`
- Dense 的 `backward` 会更新自己的权重并返回输入梯度
- ReLU 的 `backward` 只应用导数掩码并返回输入梯度
- 两种行为对调用者完全透明，调用方式完全相同

这种设计的好处是：增加新的层类型（如 Sigmoid、BatchNorm、Dropout 等）完全不需要修改训练循环代码，只需保证新类实现 `forward` 和 `backward` 接口即可，极大提高了代码的可扩展性和可维护性。
