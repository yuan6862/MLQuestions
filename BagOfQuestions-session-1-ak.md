## Question: Linear Regression Fit Method Details

We are implementing linear regression `class MyOwnLinearRegression` from scratch with NumPy. The implementation shape is `X.shape == (n_samples, n_features)` and `y.shape == (n_samples,)`. The mathematical batch convention is $X \in \mathbb{R}^{n \times d}$ and $Y \in \mathbb{R}^{n \times 1}$.

Fill in the `____YOUR_CODE_HERE__N_____` blanks in this `fit` fragment.

```python
def fit(self, X, y):
    n_samples, n_features = X.shape

    self.weights = np.zeros(____YOUR_CODE_HERE__1_____)
    self.bias = ____YOUR_CODE_HERE__2_____

    for _ in range(self.n_iters):
        y_predicted = np.dot(____YOUR_CODE_HERE__3_____, ____YOUR_CODE_HERE__4_____) + self.bias

        dw = (2 / n_samples) * np.dot(____YOUR_CODE_HERE__5_____, (____YOUR_CODE_HERE__6_____ - y))
        db = (2 / n_samples) * np.sum(____YOUR_CODE_HERE__7_____ - y)

        self.weights = self.weights - self.lr * ____YOUR_CODE_HERE__8_____
        self.bias = self.bias - self.lr * ____YOUR_CODE_HERE__9_____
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

Then answer the following short questions:

1. What are the shapes of `self.weights`, `y_predicted`, `dw`, and `db`?
2. Why does the gradient use the factor `(2 / n_samples)` for this mean-squared-error convention?
3. Explain why both updates subtract `self.lr` times the corresponding gradient.

---

## 中文翻译

### 问题：线性回归 fit 方法详解

我们使用 NumPy 从零开始实现线性回归类 `MyOwnLinearRegression`。实现中的形状为 `X.shape == (n_samples, n_features)`，`y.shape == (n_samples,)`。数学批量约定为 $X \in \mathbb{R}^{n \times d}$，$Y \in \mathbb{R}^{n \times 1}$。

请填写 `fit` 代码片段中的 `____YOUR_CODE_HERE__N_____` 空白处。

填写完毕后，回答以下简答题：

1. `self.weights`、`y_predicted`、`dw` 和 `db` 的形状分别是什么？
2. 为什么在这个均方误差约定下，梯度使用因子 `(2 / n_samples)`？
3. 解释为什么两个更新都是减去 `self.lr` 乘以对应的梯度。

---

## 标准解答

### 填空答案

- `____YOUR_CODE_HERE__1_____`: `n_features`
- `____YOUR_CODE_HERE__2_____`: `0`
- `____YOUR_CODE_HERE__3_____`: `X`
- `____YOUR_CODE_HERE__4_____`: `self.weights`
- `____YOUR_CODE_HERE__5_____`: `X.T`
- `____YOUR_CODE_HERE__6_____`: `y_predicted`
- `____YOUR_CODE_HERE__7_____`: `y_predicted`
- `____YOUR_CODE_HERE__8_____`: `dw`
- `____YOUR_CODE_HERE__9_____`: `db`

### 填写完整后的代码（含逐行中文注释）

```python
def fit(self, X, y):
    n_samples, n_features = X.shape
    # 从特征矩阵 X 的形状中解包：n_samples 为样本数 n，n_features 为特征数 d

    self.weights = np.zeros(n_features)
    # 将权重向量初始化为全零，形状为 (d,)，每个特征对应一个权重参数

    self.bias = 0
    # 将偏置初始化为标量 0

    for _ in range(self.n_iters):
        # 执行 n_iters 轮梯度下降迭代

        y_predicted = np.dot(X, self.weights) + self.bias
        # 批量前向传播：计算预测值 Ŷ = XW + b
        # np.dot(X, self.weights) 执行 (n, d) × (d,) → (n,) 的矩阵-向量乘法
        # 加上标量偏置 self.bias（广播到每个样本），结果形状为 (n,)

        dw = (2 / n_samples) * np.dot(X.T, (y_predicted - y))
        # 计算 MSE 损失对权重的梯度：dL/dW = (2/n) * Xᵀ(Ŷ - Y)
        # (y_predicted - y) 为残差向量，形状为 (n,)
        # X.T 的形状为 (d, n)，与 (n,) 做矩阵-向量乘法，结果形状为 (d,)
        # 因子 (2/n_samples) 来自 MSE 损失对参数求导后的常数

        db = (2 / n_samples) * np.sum(y_predicted - y)
        # 计算 MSE 损失对偏置的梯度：dL/db = (2/n) * Σ(ŷᵢ - yᵢ)
        # np.sum 将所有样本的残差求和，结果为标量

        self.weights = self.weights - self.lr * dw
        # 梯度下降更新权重：沿梯度反方向移动，步长为学习率 self.lr

        self.bias = self.bias - self.lr * db
        # 梯度下降更新偏置：沿梯度反方向移动，步长为学习率 self.lr
```

### 简答题解答

**1. `self.weights`、`y_predicted`、`dw` 和 `db` 的形状**

| 变量 | 形状 | 说明 |
|------|------|------|
| `self.weights` | `(n_features,)` 即 `(d,)` | 每个输入特征对应一个权重，共 $d$ 个 |
| `y_predicted` | `(n_samples,)` 即 `(n,)` | 每个训练样本对应一个预测值 |
| `dw` | `(n_features,)` 即 `(d,)` | 与 `self.weights` 形状相同，才能直接相减更新 |
| `db` | 标量（scalar） | 偏置是单个数值，其梯度也是标量 |

**2. 为什么梯度中使用因子 `(2 / n_samples)`？**

因子 `(2 / n_samples)` 来自 MSE 损失函数的求导过程。MSE 损失定义为：

$$
L = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2
$$

对权重向量 $W$ 求偏导（以第 $j$ 个分量为例）：

$$
\frac{\partial L}{\partial w_j} = \frac{1}{n} \sum_{i=1}^{n} 2(\hat{y}_i - y_i) \cdot x_{ij} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) x_{ij}
$$

其中：
- 因子 $\frac{1}{n}$ 来自 MSE 的均值定义，使得损失大小与样本数无关，便于比较不同大小数据集上的模型性能；
- 因子 $2$ 来自对平方项 $(\hat{y}_i - y_i)^2$ 的幂次求导（链式法则），即 $\frac{d}{du}u^2 = 2u$。

两者合并为 $\frac{2}{n}$，即代码中的 `(2 / n_samples)`。

对偏置 $b$ 同理：
$$
\frac{\partial L}{\partial b} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)
$$

**3. 为什么两个更新都是减去学习率乘以对应梯度？**

这是**梯度下降（Gradient Descent）**的核心原理。目标是最小化损失函数 $L(\mathbf{w}, b)$。梯度 $\nabla_{\mathbf{w}} L$ 指向损失函数在当前点增大最快的方向；因此，沿梯度的**反方向**移动，可以使损失减小。

更新规则为：

$$
W \leftarrow W - \alpha \cdot \frac{\partial L}{\partial W}, \qquad b \leftarrow b - \alpha \cdot \frac{\partial L}{\partial b}
$$

其中 $\alpha$（即代码中的 `self.lr`）是学习率，控制每一步移动的幅度：
- 学习率过大：步长过大，可能在最优解附近震荡甚至发散，损失不降反升。
- 学习率过小：每步更新微小，收敛极慢，需要更多迭代次数才能接近最优解。

关键点总结：**减号**体现了"沿梯度反方向"的含义——如果某个方向使损失增大（正梯度），就往反方向（减小方向）更新参数；如果梯度为负，减去负数即为加法，参数向使损失减小的方向移动。两个参数（`weights` 和 `bias`）各自独立地按其对应梯度更新，互不干扰。
