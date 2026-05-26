## Question: Linear Regression from Scratch

We are implementing linear regression `class MyOwnLinearRegression` from scratch with NumPy. The model receives a feature matrix `X` with shape `(n_samples, n_features)` and a target vector `y` with shape `(n_samples,)`. In mathematical notation, this corresponds to $X \in \mathbb{R}^{n \times d}$ and $Y \in \mathbb{R}^{n \times 1}$. The batch prediction rule is

$$
\hat{Y}=XW+\mathbf{1}b.
$$

Fill in the `____YOUR_CODE_HERE__N_____` blanks in the code skeleton below.

```python
class MyOwnLinearRegression:
    def __init__(self, learning_rate=0.0001, n_iters=30000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(____YOUR_CODE_HERE__1_____)
        self.bias = ____YOUR_CODE_HERE__2_____

        for _ in range(self.n_iters):
            y_predicted = np.dot(____YOUR_CODE_HERE__3_____, ____YOUR_CODE_HERE__4_____) + self.bias

            dw = (2 / n_samples) * np.dot(____YOUR_CODE_HERE__5_____, (y_predicted - y))
            db = (2 / n_samples) * np.sum(____YOUR_CODE_HERE__6_____)

            self.weights = self.weights - self.lr * ____YOUR_CODE_HERE__7_____
            self.bias = self.bias - self.lr * ____YOUR_CODE_HERE__8_____

    def predict(self, X):
        y_predicted = np.dot(____YOUR_CODE_HERE__9_____, ____YOUR_CODE_HERE__10_____) + self.bias
        return y_predicted
```

Your answer goes here, after the `:`:

- `____YOUR_CODE_HERE__1_____`:
- `____YOUR_CODE_HERE__2_____`:
- `____YOUR_CODE_HERE__3_____`:
- `____YOUR_CODE_HERE__4_____`:
- `____YOUR_CODE_HERE__5_____`:
- `____YOUR_CODE_HERE__6_____`:
- `____YOUR_CODE_HERE__7_____`:
- `____YOUR_CODE_HERE__8_____`:
- `____YOUR_CODE_HERE__9_____`:
- `____YOUR_CODE_HERE__10_____`:

Then answer the following short questions:

1. Why should `self.weights` have one entry for each feature, and what is the role of `self.bias`?
2. Why do we use `np.dot(X, self.weights)` instead of elementwise multiplication `X * self.weights` for prediction?
3. In the line for `dw`, why do we use `X.T`, and what shape should `dw` have?

---

## 中文翻译

### 问题：从零开始实现线性回归

我们使用 NumPy 从零开始实现线性回归类 `MyOwnLinearRegression`。模型接收形状为 `(n_samples, n_features)` 的特征矩阵 `X` 和形状为 `(n_samples,)` 的目标向量 `y`。用数学符号表示为 $X \in \mathbb{R}^{n \times d}$，$Y \in \mathbb{R}^{n \times 1}$。批量预测公式为

$$
\hat{Y}=XW+\mathbf{1}b.
$$

请填写代码框架中的 `____YOUR_CODE_HERE__N_____` 空白处。

填写完毕后，回答以下简答题：

1. 为什么 `self.weights` 应该为每个特征保留一个条目？`self.bias` 的作用是什么？
2. 为什么在预测时使用 `np.dot(X, self.weights)` 而不是逐元素乘法 `X * self.weights`？
3. 在计算 `dw` 的那一行，为什么使用 `X.T`？`dw` 的形状应该是什么？

---

## 标准解答

### 填空答案

- `____YOUR_CODE_HERE__1_____`: `n_features`
- `____YOUR_CODE_HERE__2_____`: `0`
- `____YOUR_CODE_HERE__3_____`: `X`
- `____YOUR_CODE_HERE__4_____`: `self.weights`
- `____YOUR_CODE_HERE__5_____`: `X.T`
- `____YOUR_CODE_HERE__6_____`: `y_predicted - y`
- `____YOUR_CODE_HERE__7_____`: `dw`
- `____YOUR_CODE_HERE__8_____`: `db`
- `____YOUR_CODE_HERE__9_____`: `X`
- `____YOUR_CODE_HERE__10_____`: `self.weights`

### 填写完整后的代码（含逐行中文注释）

```python
class MyOwnLinearRegression:
    def __init__(self, learning_rate=0.0001, n_iters=30000):
        self.lr = learning_rate          # 保存学习率，控制每次梯度下降步长的大小
        self.n_iters = n_iters           # 保存迭代次数，即梯度下降循环的总轮数
        self.weights = None              # 初始化权重为 None，fit 时再设置
        self.bias = None                 # 初始化偏置为 None，fit 时再设置

    def fit(self, X, y):
        n_samples, n_features = X.shape  # 从 X 的形状中解包样本数 n 和特征数 d

        self.weights = np.zeros(n_features)  # 将权重初始化为全零向量，形状为 (d,)，每个特征对应一个权重
        self.bias = 0                        # 将偏置初始化为标量 0

        for _ in range(self.n_iters):        # 重复梯度下降 n_iters 次
            y_predicted = np.dot(X, self.weights) + self.bias
            # 计算批量预测值：Ŷ = XW + b，形状为 (n,)

            dw = (2 / n_samples) * np.dot(X.T, (y_predicted - y))
            # 计算权重的梯度：dL/dW = (2/n) * Xᵀ(Ŷ - Y)，形状为 (d,)
            # X.T 的形状为 (d, n)，(y_predicted - y) 的形状为 (n,)，点积结果为 (d,)

            db = (2 / n_samples) * np.sum(y_predicted - y)
            # 计算偏置的梯度：dL/db = (2/n) * Σ(ŷᵢ - yᵢ)，结果为标量

            self.weights = self.weights - self.lr * dw
            # 沿梯度反方向更新权重，使损失减小

            self.bias = self.bias - self.lr * db
            # 沿梯度反方向更新偏置，使损失减小

    def predict(self, X):
        y_predicted = np.dot(X, self.weights) + self.bias
        # 使用训练好的权重和偏置计算预测值：Ŷ = XW + b
        return y_predicted               # 返回预测结果，形状为 (n,)
```

### 简答题解答

**1. 为什么 `self.weights` 应该为每个特征保留一个条目？`self.bias` 的作用是什么？**

线性回归的预测公式为 $\hat{y}_i = w_1 x_{i1} + w_2 x_{i2} + \cdots + w_d x_{id} + b$。每个特征 $x_{ij}$ 都有一个独立的权重 $w_j$，表示该特征对预测目标的贡献程度（斜率）。因此，`self.weights` 必须包含 $d$ 个条目，与特征数量一一对应。

`self.bias`（偏置项 $b$）的作用是为模型提供一个与特征无关的常数偏移量。它使得回归直线（或超平面）不必强制通过原点，从而能拟合目标值的整体均值偏移。如果没有偏置，当所有特征均为 0 时，预测值必然为 0，这在实际问题中往往是不合理的。

**2. 为什么在预测时使用 `np.dot(X, self.weights)` 而不是逐元素乘法 `X * self.weights`？**

`np.dot(X, self.weights)` 执行的是矩阵-向量乘法：$X \in \mathbb{R}^{n \times d}$ 与 $W \in \mathbb{R}^{d}$ 相乘，结果为 $\mathbb{R}^{n}$。对于第 $i$ 个样本，它计算的是 $\sum_{j=1}^{d} x_{ij} w_j$，即各特征与对应权重的加权求和，这正是多元线性回归所需要的。

`X * self.weights` 是逐元素（广播）乘法，结果形状为 $(n, d)$，第 $i$ 行第 $j$ 列的元素为 $x_{ij} \cdot w_j$，并没有将同一样本的各特征贡献加总。因此，逐元素乘法无法给出正确的预测值，只有矩阵点积才能实现各特征贡献的求和。

**3. 在计算 `dw` 的那一行，为什么使用 `X.T`？`dw` 的形状应该是什么？**

MSE 损失对权重向量 $W$ 的梯度推导如下：

$$
L = \frac{1}{n}\sum_{i=1}^n (\hat{y}_i - y_i)^2, \quad \hat{Y} = XW + b
$$

$$
\frac{\partial L}{\partial W} = \frac{2}{n} X^\top (\hat{Y} - Y)
$$

$X^\top$ 的形状为 $(d, n)$，$(\hat{Y} - Y)$ 的形状为 $(n,)$，二者点积的结果形状为 $(d,)$。这样就将 $n$ 个样本的误差信号"累积"到每个特征对应的权重梯度上。

因此，`dw` 的形状为 `(n_features,)`，即 $(d,)$，与 `self.weights` 的形状完全一致，才能直接相减进行更新。
