## Question: Debug the Dense Layer

In our own NumPy neural-network implementation, a dense layer should use row-vector batches. For a batch input `input` with shape `(B, input_units)`, `self.weights` has shape `(input_units, output_units)`, `self.biases` has shape `(output_units,)`, and `grad_output` has shape `(B, output_units)`. A student writes the following incorrect dense layer:

```python
class Dense(Layer):
    def forward(self, input):
        self.input = input
        return input * self.weights + self.biases

    def backward(self, grad_output):
        grad_weights = self.input.T * grad_output
        grad_biases = np.sum(grad_output, axis=0)
        grad_input = grad_output * self.weights.T
        self.weights = self.weights + self.learning_rate * grad_weights
        self.biases = self.biases + self.learning_rate * grad_biases
        return grad_input
```

1. Explain why `input * self.weights` is not the correct affine transformation for a dense layer. Write the corrected `forward` line, preserving `self.input = input`.
2. Explain why `self.input.T * grad_output` and `grad_output * self.weights.T` are wrong for the two backward matrix multiplications. Write the corrected `grad_weights` and `grad_input` lines.
3. Explain the correct direction of the gradient-descent update. Rewrite the corrected updates for `self.weights` and `self.biases`.
4. For `B=128`, `input_units=64`, and `output_units=32`, check the shapes of `grad_weights`, `grad_biases`, and `grad_input`.

---

## 中文翻译

**问题：调试全连接层**

在我们用 NumPy 从零实现的神经网络中，全连接层使用行向量批次。对于形状为 `(B, input_units)` 的批次输入 `input`，`self.weights` 形状为 `(input_units, output_units)`，`self.biases` 形状为 `(output_units,)`，`grad_output` 形状为 `(B, output_units)`。一位同学写出了如下错误的全连接层代码（见原题）。

1. 解释为什么 `input * self.weights` 不是全连接层正确的仿射变换。写出修正后的 `forward` 一行代码，保留 `self.input = input`。
2. 解释为什么 `self.input.T * grad_output` 和 `grad_output * self.weights.T` 对两个反向矩阵乘法是错的。写出修正后的 `grad_weights` 和 `grad_input` 行。
3. 解释梯度下降更新的正确方向。重写修正后的 `self.weights` 和 `self.biases` 更新。
4. 对于 `B=128`、`input_units=64`、`output_units=32`，验证 `grad_weights`、`grad_biases` 和 `grad_input` 的形状。

---

## 标准解答

### 第1题

**`input * self.weights` 的错误原因：**

- `input` 的形状为 `(B, input_units)`
- `self.weights` 的形状为 `(input_units, output_units)`
- 当 `input_units ≠ output_units` 时，两者形状不匹配，NumPy 的逐元素乘法 `*` 会报错或产生广播错误
- 即使形状偶然匹配，逐元素乘法也**不是**矩阵乘法，无法实现"每个输入神经元连接到每个输出神经元"的全连接语义

**正确的仿射变换应使用矩阵乘法：**

$$
Z = X \cdot W + b \quad \text{其中 } X \in \mathbb{R}^{B \times d_{in}},\ W \in \mathbb{R}^{d_{in} \times d_{out}},\ b \in \mathbb{R}^{1 \times d_{out}}
$$

**修正后的 `forward` 代码：**

```python
def forward(self, input):
    self.input = input                              # 存储输入，供反向传播计算梯度使用
    return input @ self.weights + self.biases       # 正确的仿射变换：矩阵乘法 + 偏置（广播）
```

---

### 第2题

**`self.input.T * grad_output` 的错误：**

- `self.input` 形状 `(B, input_units)`，其转置 `.T` 形状为 `(input_units, B)`
- `grad_output` 形状为 `(B, output_units)`
- 形状 `(input_units, B)` 与 `(B, output_units)` 无法逐元素相乘（广播不兼容）
- 正确的权重梯度公式为矩阵乘法：$\frac{\partial L}{\partial W} = X^T \cdot \text{grad\_output}$，结果形状应为 `(input_units, output_units)` 与 $W$ 相同

**`grad_output * self.weights.T` 的错误：**

- `grad_output` 形状 `(B, output_units)`，`self.weights.T` 形状 `(output_units, input_units)`
- 逐元素乘法 `*` 形状不匹配
- 正确的输入梯度公式为矩阵乘法：$\frac{\partial L}{\partial X} = \text{grad\_output} \cdot W^T$，结果形状为 `(B, input_units)` 与输入 $X$ 相同

**修正后的代码：**

```python
grad_weights = self.input.T @ grad_output    # 正确：(input_units,B) @ (B,output_units) = (input_units,output_units)
grad_input = grad_output @ self.weights.T    # 正确：(B,output_units) @ (output_units,input_units) = (B,input_units)
```

---

### 第3题

**梯度下降更新的正确方向：**

梯度下降的核心是**沿梯度的反方向**更新参数以减小损失。原代码中写的是 `weights + learning_rate * grad_weights`（加法），这是**梯度上升**（增大损失），方向错误。

正确更新规则为：

$$
W \leftarrow W - \eta \cdot \frac{\partial L}{\partial W}, \quad b \leftarrow b - \eta \cdot \frac{\partial L}{\partial b}
$$

**修正后的更新代码：**

```python
self.weights = self.weights - self.learning_rate * grad_weights  # 减去梯度×学习率，沿负梯度方向更新
self.biases  = self.biases  - self.learning_rate * grad_biases   # 同样沿负梯度方向更新偏置
```

---

### 第4题

**形状验证（B=128，input_units=64，output_units=32）：**

| 变量 | 计算过程 | 期望形状 | 是否正确 |
|---|---|---|---|
| `grad_weights` | `self.input.T @ grad_output` = `(64,128) @ (128,32)` | `(64, 32)` = `(input_units, output_units)` | 与 `self.weights` 形状一致 ✓ |
| `grad_biases` | `np.sum(grad_output, axis=0)` = sum over `(128,32)` along axis 0 | `(32,)` = `(output_units,)` | 与 `self.biases` 形状一致 ✓ |
| `grad_input` | `grad_output @ self.weights.T` = `(128,32) @ (32,64)` | `(128, 64)` = `(B, input_units)` | 与 `input` 形状一致，可继续反传 ✓ |

所有梯度形状均与对应参数或上游激活匹配，确保反向传播可以正确进行。
