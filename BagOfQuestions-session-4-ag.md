## Question: Activation Layer Variants

In our own NumPy neural-network implementation, an activation layer stores its incoming array as `self.input` during `forward` so that `backward` can compute a local derivative. The existing ReLU layer uses the pattern:

```python
class ReLU(Layer):
    def forward(self, input):
        self.input = input
        return np.maximum(0, input)

    def backward(self, grad_output):
        relu_grad = self.input > 0
        return grad_output * relu_grad
```

1. Write the mathematical formulas for sigmoid and Leaky ReLU with slope $\alpha=0.01$ on the negative side. Draw ReLU, sigmoid, and Leaky ReLU on the same axes.
2. Write complete `Sigmoid(Layer)` and `LeakyReLU(Layer)` classes using the same `forward(self, input)` and `backward(self, grad_output)` interface. Your code should store `self.input`, not a differently named variable.
3. Explain one possible advantage of Leaky ReLU compared with ReLU, and one possible disadvantage of sigmoid in deeper networks.
4. If an activation layer has no trainable weights or biases, why does it still need a `backward` method during backpropagation?

---

## 中文翻译

**问题：激活层变体**

在我们用 NumPy 从零实现的神经网络中，激活层在 `forward` 期间将输入数组存储为 `self.input`，以便 `backward` 计算局部导数。现有的 ReLU 层使用上述模式（见原题代码）。

1. 写出 sigmoid 和 Leaky ReLU（负侧斜率 $\alpha=0.01$）的数学公式。在同一坐标系上画出 ReLU、sigmoid 和 Leaky ReLU。
2. 使用相同的 `forward(self, input)` 和 `backward(self, grad_output)` 接口，写出完整的 `Sigmoid(Layer)` 和 `LeakyReLU(Layer)` 类。代码中应使用 `self.input`，不要使用其他变量名。
3. 解释 Leaky ReLU 相比 ReLU 的一个可能优势，以及 sigmoid 在较深网络中的一个可能劣势。
4. 如果一个激活层没有可训练的权重或偏置，为什么它在反向传播过程中仍然需要 `backward` 方法？

---

## 标准解答

### 第1题

**Sigmoid 的数学公式：**

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

导数（用输出 $s = \sigma(x)$ 表示）：

$$
\sigma'(x) = \sigma(x)(1 - \sigma(x)) = s(1-s)
$$

**Leaky ReLU 的数学公式（$\alpha = 0.01$）：**

$$
\text{LeakyReLU}(x) = \begin{cases} x & \text{if } x > 0 \\ 0.01\,x & \text{if } x \leq 0 \end{cases}
$$

导数：

$$
\text{LeakyReLU}'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0.01 & \text{if } x \leq 0 \end{cases}
$$

**三种激活函数示意图（同一坐标系）：**

```
y
^
|         /  ← ReLU（x>0时斜率1，x≤0时为0）
|        /
|       /
|------/-----------> x
|      0
|
|    /   ← Leaky ReLU（x>0斜率1，x≤0斜率0.01，几乎水平但不为零）
|   /
|  /
|./
-/..........-----------> x
  小斜率0.01

sigmoid：S形曲线，输出范围(0,1)
1 |              ___________
  |           __/
  |         _/
0.5|--------/--
  |       _/
  |    __/
0 |___/
  +-----|-----|--> x
       -2     2
```

---

### 第2题

**完整代码实现：**

```python
class Sigmoid(Layer):
    def forward(self, input):
        self.input = input                          # 存储输入，反向传播时计算导数所需
        return 1.0 / (1.0 + np.exp(-input))        # sigmoid 公式：1/(1+e^{-x})

    def backward(self, grad_output):
        sigmoid_out = 1.0 / (1.0 + np.exp(-self.input))  # 重新计算 sigmoid 输出值
        sigmoid_grad = sigmoid_out * (1.0 - sigmoid_out)  # sigmoid 导数：σ(x)·(1-σ(x))
        return grad_output * sigmoid_grad                  # 链式法则：上游梯度×局部导数


class LeakyReLU(Layer):
    def __init__(self, alpha=0.01):
        self.alpha = alpha                          # 负侧的斜率，默认0.01

    def forward(self, input):
        self.input = input                          # 存储输入，反向传播时判断正负区域
        return np.where(input > 0, input, self.alpha * input)  # 正侧保持，负侧乘以alpha

    def backward(self, grad_output):
        leaky_grad = np.where(self.input > 0, 1.0, self.alpha)  # 正侧导数=1，负侧导数=alpha
        return grad_output * leaky_grad                          # 链式法则：上游梯度×局部导数
```

---

### 第3题

**Leaky ReLU 相比 ReLU 的一个优势：**

Leaky ReLU 解决了 ReLU 的**"死亡神经元"（Dying ReLU）**问题。当 ReLU 的输入为负时，导数为 0，梯度完全被截断，该神经元在后续训练中将永远无法被激活（梯度为 0，权重不更新）。Leaky ReLU 在负侧保留一个小斜率（$\alpha=0.01$），使得梯度仍能以极小的值通过，避免神经元"死亡"，有助于更稳定的训练。

**Sigmoid 在深层网络中的一个劣势：**

Sigmoid 存在严重的**梯度消失（Vanishing Gradient）**问题。sigmoid 的导数最大值仅约为 0.25（在 $x=0$ 处），且在 $|x|$ 较大时趋近于 0。在深层网络中，反向传播需要将多层的梯度相乘，每经过一个 sigmoid 层梯度最多缩小为原来的 1/4，经过多层后梯度指数级衰减，导致靠近输入的层几乎无法学习。

---

### 第4题

**激活层无参数仍需 `backward` 方法的原因：**

反向传播是一个**链式法则（Chain Rule）**的过程。即使激活层没有自己的可训练参数（因此不需要更新权重），它仍然是计算图中的一个节点，**必须将梯度从其输出端传递回其输入端**。

具体来说：
- 激活层之前的层（通常是全连接层）需要接收"从激活层输入端流出的梯度"才能更新自己的权重
- 激活层的 `backward` 方法计算的是 $\frac{\partial L}{\partial \text{input}} = \frac{\partial L}{\partial \text{output}} \times \frac{\partial \text{output}}{\partial \text{input}}$
- 如果激活层没有 `backward`，梯度将在此截断，前面所有层都无法更新

因此，`backward` 方法对于激活层而言不是"更新自身参数"，而是"传递梯度信号"，这对整个反向传播链的正确运行至关重要。
