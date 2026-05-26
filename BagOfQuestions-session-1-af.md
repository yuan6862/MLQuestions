## Question: Debug Linear Regression from Scratch

We are implementing linear regression `class MyOwnLinearRegression` from scratch with NumPy. The feature matrix has shape `X.shape == (50, 4)`, the target vector has shape `y.shape == (50,)`, and `self.weights.shape == (4,)`. A correct multiple linear regression prediction should represent

$$
\hat y_i = w_1x_{i1} + w_2x_{i2} + w_3x_{i3} + w_4x_{i4} + b.
$$

A student writes the following incorrect code inside the `fit` function:

```python
y_predicted = X * self.weights + self.bias

dw = (2 / n_samples) * X.T * (y_predicted - y)
db = (2 / n_samples) * np.sum(y_predicted - y)

self.weights = self.weights + self.lr * dw
self.bias = self.bias + self.lr * db
```

1. Explain what is wrong with `X * self.weights` for multiple linear regression, and write the corrected prediction line using `np.dot`.
2. State the corrected shape of `y_predicted`, explain what is wrong with `X.T * (y_predicted - y)` for `dw`, and write the corrected `dw` line using `np.dot`.
3. State the corrected shape of `dw` and explain why checking array shapes is useful when debugging linear regression from scratch.
4. Explain why the update direction is wrong in `self.weights = self.weights + self.lr * dw`, then write the corrected weight and bias update lines.

---

## 中文翻译

### 问题：调试从零开始的线性回归

我们使用 NumPy 从零开始实现线性回归类 `MyOwnLinearRegression`。特征矩阵的形状为 `X.shape == (50, 4)`，目标向量的形状为 `y.shape == (50,)`，权重的形状为 `self.weights.shape == (4,)`。正确的多元线性回归预测公式为

$$
\hat y_i = w_1x_{i1} + w_2x_{i2} + w_3x_{i3} + w_4x_{i4} + b.
$$

某同学在 `fit` 函数中写了以下有错误的代码：

```python
y_predicted = X * self.weights + self.bias

dw = (2 / n_samples) * X.T * (y_predicted - y)
db = (2 / n_samples) * np.sum(y_predicted - y)

self.weights = self.weights + self.lr * dw
self.bias = self.bias + self.lr * db
```

1. 解释为什么 `X * self.weights` 对于多元线性回归是错误的，并写出使用 `np.dot` 的正确预测行。
2. 说明 `y_predicted` 的正确形状，解释 `X.T * (y_predicted - y)` 用于计算 `dw` 时有何错误，并写出使用 `np.dot` 的正确 `dw` 计算行。
3. 说明 `dw` 的正确形状，并解释为什么在调试从零开始的线性回归时检查数组形状很有用。
4. 解释 `self.weights = self.weights + self.lr * dw` 中更新方向为何有误，然后写出正确的权重和偏置更新行。

---

## 标准解答

### 第1题：`X * self.weights` 的错误及正确的预测行

**错误分析：**

`X * self.weights` 是 NumPy 的广播逐元素乘法。`X` 的形状为 `(50, 4)`，`self.weights` 的形状为 `(4,)`，广播后逐元素相乘的结果形状仍为 `(50, 4)`。这意味着每个样本 $i$ 得到的是一个长度为 4 的向量 $[x_{i1}w_1,\ x_{i2}w_2,\ x_{i3}w_3,\ x_{i4}w_4]$，而不是所需的标量预测值 $\hat{y}_i = \sum_{j=1}^{4} x_{ij}w_j$。逐元素乘法只做了"对位相乘"，没有把各特征的贡献求和，因此得到的不是正确的线性回归预测。

**正确的预测行：**

```python
y_predicted = np.dot(X, self.weights) + self.bias
```

`np.dot(X, self.weights)` 执行矩阵-向量乘法：$(50, 4) \times (4,) \to (50,)$，对每个样本计算 $\sum_{j=1}^{4} x_{ij}w_j$，再加上偏置 `self.bias`，结果形状为 `(50,)`，与 `y` 一致。

### 第2题：`y_predicted` 的正确形状及 `dw` 的错误

**`y_predicted` 的正确形状：**

使用正确的 `np.dot(X, self.weights) + self.bias` 后，`y_predicted` 的形状为 `(50,)`，即每个样本对应一个标量预测值。

**`X.T * (y_predicted - y)` 的错误分析：**

`X.T` 的形状为 `(4, 50)`，`(y_predicted - y)` 的形状为 `(50,)`。`X.T * (y_predicted - y)` 是广播逐元素乘法，结果形状为 `(4, 50)`：即对 `X.T` 的每一行（每个特征维度）都逐元素乘以误差向量，但没有对样本维度（50）求和。这样得到的结果形状为 `(4, 50)`，而权重梯度应为 `(4,)`。这会导致形状不匹配，权重更新无法正确进行。

MSE 对 $W$ 的正确梯度为：
$$
\frac{\partial L}{\partial W} = \frac{2}{n} X^\top (\hat{Y} - Y)
$$
这里需要的是矩阵乘法（对所有样本的误差求和），而不是逐元素乘法。

**正确的 `dw` 计算行：**

```python
dw = (2 / n_samples) * np.dot(X.T, (y_predicted - y))
```

`np.dot(X.T, (y_predicted - y))` 执行 $(4, 50) \times (50,) \to (4,)$ 的矩阵-向量乘法，对所有 50 个样本的误差信号求和，得到每个特征维度的梯度。

### 第3题：`dw` 的正确形状及检查数组形状的意义

**`dw` 的正确形状：**

`dw` 的形状应为 `(4,)`，与 `self.weights` 的形状 `(4,)` 完全一致，这样才能在更新步骤中直接相减。

**检查数组形状的意义：**

在从零开始实现线性回归（或任何神经网络）时，检查数组形状是调试的最有效手段之一，原因如下：

1. **NumPy 的广播机制会"静默地"掩盖错误**：例如 `X * self.weights` 不会报错（两者可以广播），但结果语义完全错误，形状 `(50, 4)` 而非预期的 `(50,)`。如果不检查形状，这类错误很难发现。
2. **形状不一致会直接暴露逻辑错误**：如果某一步的结果形状与预期不符（例如 `dw` 形状为 `(4, 50)` 而非 `(4,)`），就说明该步的运算方式有误（用了逐元素乘法而非矩阵乘法）。
3. **沿着数据流逐步打印形状**（如 `print(dw.shape)`）可以迅速定位出问题的具体行，大大缩短调试时间。

### 第4题：更新方向错误的原因及正确的更新行

**更新方向错误的原因：**

梯度下降的目标是最小化损失函数 $L$。参数更新的正确方向是**沿梯度的反方向**移动，因为梯度指向损失增大最快的方向，而我们希望损失减小。正确的更新规则为：

$$
W \leftarrow W - \alpha \cdot \frac{\partial L}{\partial W}
$$

但该同学写的是 `self.weights = self.weights + self.lr * dw`，即**加上梯度**，这会使权重沿着损失增大的方向移动，导致损失不断增大，模型发散而非收敛。这是**梯度上升**（gradient ascent）而非梯度下降。

**正确的权重和偏置更新行：**

```python
self.weights = self.weights - self.lr * dw   # 沿梯度反方向更新权重，使损失减小
self.bias = self.bias - self.lr * db          # 沿梯度反方向更新偏置，使损失减小
```
