## Question: Alternative Activation Layers

In our own NumPy neural-network implementation, we can replace ReLU with other activation functions while keeping the same layer interface: `forward(self, input)` returns the layer output, and `backward(self, grad_output)` returns the gradient with respect to the layer input.

1. Write the sigmoid formula and its derivative in terms of the sigmoid output. Then write the Leaky ReLU formula and its derivative using negative-side slope $\alpha=0.01$.
2. Write your code implementation for `class Sigmoid(Layer)` and `class LeakyReLU(Layer)`. In both classes, the forward method should store `self.input = input` before returning the activation.
3. Draw ReLU and Leaky ReLU on the same axes. Use the drawing to explain the possible advantage of Leaky ReLU when many inputs are negative.
4. Explain why sigmoid outputs are useful as probabilities in binary classification but can be less convenient inside many hidden layers.

---

## 中文翻译

**问题：替代激活层**

在我们用 NumPy 从零实现的神经网络中，可以用其他激活函数替换 ReLU，同时保持相同的层接口：`forward(self, input)` 返回层输出，`backward(self, grad_output)` 返回关于层输入的梯度。

1. 写出 sigmoid 公式及其用 sigmoid 输出表示的导数。然后写出 Leaky ReLU 公式及其负侧斜率 $\alpha=0.01$ 的导数。
2. 写出 `class Sigmoid(Layer)` 和 `class LeakyReLU(Layer)` 的代码实现。在两个类中，`forward` 方法都应在返回激活之前存储 `self.input = input`。
3. 在同一坐标系上画出 ReLU 和 Leaky ReLU。利用示意图解释当许多输入为负时，Leaky ReLU 的可能优势。
4. 解释为什么 sigmoid 输出在二分类中作为概率很有用，但在多个隐藏层内部可能不太方便。

---

## 标准解答

### 第1题

**Sigmoid 公式：**

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

**Sigmoid 导数（用输出 $s = \sigma(x)$ 表示）：**

$$
\frac{d\sigma}{dx} = \sigma(x)\bigl(1 - \sigma(x)\bigr) = s(1-s)
$$

推导：由链式法则，$\frac{d}{dx}\bigl(1+e^{-x}\bigr)^{-1} = e^{-x}/(1+e^{-x})^2 = \sigma(x)(1-\sigma(x))$

**Leaky ReLU 公式（$\alpha = 0.01$）：**

$$
f(x) = \begin{cases} x & \text{if } x > 0 \\ 0.01\,x & \text{if } x \leq 0 \end{cases}
$$

**Leaky ReLU 导数：**

$$
f'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0.01 & \text{if } x \leq 0 \end{cases}
$$

---

### 第2题

**代码实现：**

```python
class Sigmoid(Layer):
    def forward(self, input):
        self.input = input                              # 存储输入，反向传播时重新计算sigmoid输出以得到导数
        return 1.0 / (1.0 + np.exp(-input))            # sigmoid 激活：将任意实数映射到 (0,1) 区间

    def backward(self, grad_output):
        s = 1.0 / (1.0 + np.exp(-self.input))          # 重新计算 sigmoid(input)，即前向传播的输出值
        sigmoid_grad = s * (1.0 - s)                   # sigmoid 导数公式：σ(x)·(1-σ(x))，最大值约0.25
        return grad_output * sigmoid_grad               # 链式法则：将上游梯度乘以局部导数后向前传递


class LeakyReLU(Layer):
    def __init__(self, alpha=0.01):
        self.alpha = alpha                              # 负侧斜率，默认0.01，防止梯度完全为零

    def forward(self, input):
        self.input = input                              # 存储输入，反向传播时判断每个元素的正负
        return np.where(input > 0, input, self.alpha * input)  # 正侧直接通过，负侧缩放为 alpha*x

    def backward(self, grad_output):
        leaky_grad = np.where(self.input > 0, 1.0, self.alpha) # 正侧导数为1，负侧导数为alpha（非零）
        return grad_output * leaky_grad                        # 链式法则：梯度在正负侧均可通过
```

---

### 第3题

**ReLU 与 Leaky ReLU 对比示意图：**

```
y
^
|          /  ← ReLU（x>0斜率=1）
|         /
|        /
|       /
|------/-----------> x
       0
       ReLU在x≤0处：y=0（完全截断）

y
^
|          /  ← Leaky ReLU（x>0斜率=1）
|         /
|        /
|       /
|------/-----------> x
|    ./   ← Leaky ReLU（x≤0斜率=0.01，极小正斜率）
|  ./
|./
```

**当大量输入为负时 Leaky ReLU 的优势：**

考虑一个神经元，其前一层输出大量负值（例如权重初始化不当或某次批次数据偏移）：

- 使用 **ReLU**：所有负输入的导数均为 0，梯度完全为零，该神经元"死亡"——无论后续数据如何变化，权重永远不再更新，神经元永久失效。
- 使用 **Leaky ReLU**：负输入的导数为 0.01（非零），梯度仍以小幅度传递，权重仍会缓慢调整，神经元有机会"复活"并适应新的数据分布。

因此，当网络中许多神经元接收到负激活时（这在训练初期较常见），Leaky ReLU 能维持梯度流动，而 ReLU 会导致大量神经元永久失活，降低网络的有效容量。

---

### 第4题

**Sigmoid 输出适合二分类概率，但不适合深层隐藏层的原因：**

**适合二分类的原因：**
- Sigmoid 将任意实数映射到 $(0, 1)$ 区间，天然可以解释为"属于正类的概率"
- 在二分类的输出层，单个 sigmoid 神经元输出 $\hat{y} \in (0,1)$，配合二元交叉熵损失具有简洁的梯度形式 $\frac{\partial L}{\partial z} = \hat{y} - y$

**在深层隐藏层不便的原因——梯度消失（Vanishing Gradient）：**

- Sigmoid 导数 $s(1-s)$ 的最大值仅约为 **0.25**（当 $s=0.5$ 时），且在 $|x|$ 增大时迅速趋近于 0
- 在深层网络中，反向传播需将每层的局部梯度相乘。经过 $L$ 个 sigmoid 层后，梯度最多缩小为 $(0.25)^L$：
  - $L=4$：梯度缩小到约 $0.004$
  - $L=10$：梯度缩小到约 $10^{-6}$
- 靠近输入的层接收到的梯度极小，权重几乎不更新，**学习速度极慢甚至停滞**
- 此外，sigmoid 输出均值约为 0.5（非零均值），会引入额外的偏移效应，进一步减缓收敛

相比之下，ReLU 在正区域的导数为 1，梯度在正区域可以完整传递，不会因层数增多而消失，因此更适合深层隐藏层。
