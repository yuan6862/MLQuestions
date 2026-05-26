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

---

## 中文翻译

### 问题：激活层变体

在我们自己的 NumPy 神经网络实现中，激活层在 `forward` 时将输入数组存储为 `self.input`，以便 `backward` 时能计算局部导数。现有的 ReLU 层使用如下模式：

```python
class ReLU(Layer):
    def forward(self, input):
        self.input = input
        return np.maximum(0, input)

    def backward(self, grad_output):
        relu_grad = self.input > 0
        return grad_output * relu_grad
```

1. 写出 sigmoid 和负半轴斜率为 $\alpha=0.01$ 的 Leaky ReLU 的数学公式。在同一坐标轴上画出 ReLU、sigmoid 和 Leaky ReLU 的图像。
2. 使用相同的 `forward(self, input)` 和 `backward(self, grad_output)` 接口，写出完整的 `Sigmoid(Layer)` 和 `LeakyReLU(Layer)` 类。代码中应存储 `self.input`，不要使用其他变量名。

---

## 标准解答

**第1题：数学公式**

**Sigmoid：**

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

导数：$\sigma'(x) = \sigma(x)(1 - \sigma(x))$

**Leaky ReLU（$\alpha = 0.01$）：**

$$\text{LeakyReLU}(x) = \begin{cases} x & x > 0 \\ 0.01x & x \leq 0 \end{cases}$$

导数：$\text{LeakyReLU}'(x) = \begin{cases} 1 & x > 0 \\ 0.01 & x \leq 0 \end{cases}$

**图像描述（三者对比）：**

```
输出
 |        /  ← ReLU（x>0时斜率1，x≤0时为0）
 |       /
 |------/----------→ x
 |
 
 |    __--------1  ← Sigmoid（S形，输出在0到1之间）
 |   /
 |--/------------→ x
 
 |        /  ← LeakyReLU（x>0斜率1，x<0斜率0.01）
 |       /
------  /----------→ x
   \  /
    \/（负半轴有微小斜率0.01）
```

**第2题：代码实现**

```python
class Sigmoid(Layer):
    def forward(self, input):
        self.input = input
        return 1 / (1 + np.exp(-input))

    def backward(self, grad_output):
        sigmoid_out = 1 / (1 + np.exp(-self.input))
        sigmoid_grad = sigmoid_out * (1 - sigmoid_out)
        return grad_output * sigmoid_grad


class LeakyReLU(Layer):
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, input):
        self.input = input
        return np.where(input > 0, input, self.alpha * input)

    def backward(self, grad_output):
        leaky_grad = np.where(self.input > 0, 1, self.alpha)
        return grad_output * leaky_grad
```

**关键说明：**
- `forward` 中必须保存 `self.input`，以便 `backward` 计算导数时使用
- Sigmoid 的反向传播利用了 $\sigma'(x) = \sigma(x)(1-\sigma(x))$ 的性质，重新计算 sigmoid 输出（也可在 forward 中保存 sigmoid 输出以避免重复计算）
- LeakyReLU 使用 `np.where` 在正负半轴应用不同斜率，负半轴斜率为 $\alpha=0.01$ 而非 0，解决了 ReLU 的"死亡神经元"问题
