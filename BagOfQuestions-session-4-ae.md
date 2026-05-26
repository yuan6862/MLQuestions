## Question: ReLU Layer Fill-in-the-Blank

In our own NumPy neural-network implementation, a ReLU activation layer has no trainable parameters. Its forward pass stores the incoming array in `self.input`, and its backward pass multiplies the upstream gradient by the local ReLU derivative.

Fill in the `____YOUR_CODE_HERE__N_____` blanks.

```python
class ReLU(Layer):
    def forward(self, input):
        self.input = ____YOUR_CODE_HERE__1_____
        return np.maximum(____YOUR_CODE_HERE__2_____, input)

    def backward(self, grad_output):
        relu_grad = ____YOUR_CODE_HERE__3_____ > 0
        return ____YOUR_CODE_HERE__4_____ * relu_grad
```

Your answer goes here, after the `:`:

- `____YOUR_CODE_HERE__1_____`:
- `____YOUR_CODE_HERE__2_____`:
- `____YOUR_CODE_HERE__3_____`:
- `____YOUR_CODE_HERE__4_____`:

1. Explain why `self.input` is needed in `backward` even though ReLU has no trainable parameters.
2. For `self.input = [[-2, 0, 3]]` and `grad_output = [[5, 5, 5]]`, compute the returned gradient.

---

## 中文翻译

**问题：ReLU 层填空题**

在我们用 NumPy 从零实现的神经网络中，ReLU 激活层没有可训练参数。其前向传播将输入数组存储在 `self.input` 中，反向传播将上游梯度乘以 ReLU 的局部导数。

填写 `____YOUR_CODE_HERE__N_____` 空白处。

（代码见原题）

在 `:` 后填写你的答案：

- `____YOUR_CODE_HERE__1_____`:
- `____YOUR_CODE_HERE__2_____`:
- `____YOUR_CODE_HERE__3_____`:
- `____YOUR_CODE_HERE__4_____`:

1. 解释为什么即使 ReLU 没有可训练参数，在 `backward` 中仍需要 `self.input`。
2. 对于 `self.input = [[-2, 0, 3]]` 和 `grad_output = [[5, 5, 5]]`，计算返回的梯度。

---

## 标准解答

### 填空答案

```python
class ReLU(Layer):
    def forward(self, input):
        self.input = input          # 存储输入，供反向传播使用（计算 ReLU 导数的掩码）
        return np.maximum(0, input) # 对每个元素取 max(0, x)，小于0的值被截断为0

    def backward(self, grad_output):
        relu_grad = self.input > 0  # 计算 ReLU 的导数：输入>0处为True(1)，否则为False(0)
        return grad_output * relu_grad  # 将上游梯度乘以局部导数（链式法则）
```

各填空项：
- `____YOUR_CODE_HERE__1_____`: `input`
- `____YOUR_CODE_HERE__2_____`: `0`
- `____YOUR_CODE_HERE__3_____`: `self.input`
- `____YOUR_CODE_HERE__4_____`: `grad_output`

---

### 第1题

**为什么 `backward` 需要 `self.input`（即使 ReLU 无可训练参数）：**

ReLU 的导数为：

$$
\frac{d\,\text{ReLU}(x)}{dx} = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}
$$

在反向传播中，需要将上游传来的梯度 `grad_output` 乘以 ReLU 的局部导数（链式法则）。而 ReLU 导数的值依赖于**前向传播时的输入**：只有知道每个位置的输入是正数还是非正数，才能确定该位置梯度是"通过"（乘以 1）还是"截断"（乘以 0）。

因此，即便 ReLU 本身没有参数需要更新，它仍需在前向传播时记住 `self.input`，以便在反向传播时生成正确的梯度掩码（mask）。这是反向传播中"局部梯度需要前向信息"的典型体现。

---

### 第2题

**数值计算示例：**

已知：
- `self.input = [[-2, 0, 3]]`
- `grad_output = [[5, 5, 5]]`

**步骤一：** 计算 `relu_grad = self.input > 0`

$$
\text{self.input} = [[-2, \ 0, \ 3]]
$$

- $-2 > 0$：False → 0
- $0 > 0$：False → 0（注意：0 处导数为 0）
- $3 > 0$：True → 1

$$
\text{relu\_grad} = [[0, \ 0, \ 1]]
$$

**步骤二：** 计算返回梯度 `grad_output * relu_grad`

$$
[[5, \ 5, \ 5]] \times [[0, \ 0, \ 1]] = [[0, \ 0, \ 5]]
$$

**结果：** 返回梯度为 `[[0, 0, 5]]`

- 位置 0（输入 = -2）：梯度被截断为 0，不传递梯度（"死亡"神经元）
- 位置 1（输入 = 0）：梯度也为 0（边界点取次梯度为 0）
- 位置 2（输入 = 3）：梯度正常传递，值为 5
