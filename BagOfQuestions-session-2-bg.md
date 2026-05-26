## Question: Logistic Regression Fit Method and Internal Sigmoid

We are implementing binary logistic regression `class MyOwnLogisticRegression` from scratch with NumPy. The implementation initializes one weight per feature, computes a linear score, applies the internal `_sigmoid` helper, and updates parameters by gradient descent.

Fill in the `____YOUR_CODE_HERE__N_____` blanks in this code skeleton.

```python
class MyOwnLogisticRegression:
    def __init__(self, learning_rate=0.001, n_iters=1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def _sigmoid(self, z):
        return ____YOUR_CODE_HERE__1_____

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(____YOUR_CODE_HERE__2_____)
        self.bias = ____YOUR_CODE_HERE__3_____

        for _ in range(self.n_iters):
            linear_model = np.dot(____YOUR_CODE_HERE__4_____, ____YOUR_CODE_HERE__5_____) + self.bias
            y_predicted = self._sigmoid(____YOUR_CODE_HERE__6_____)

            dw = (1 / n_samples) * np.dot(____YOUR_CODE_HERE__7_____, (____YOUR_CODE_HERE__8_____ - y))
            db = (1 / n_samples) * np.sum(____YOUR_CODE_HERE__9_____ - y)

            self.weights -= self.lr * ____YOUR_CODE_HERE__10_____
            self.bias -= self.lr * ____YOUR_CODE_HERE__11_____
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
- `____YOUR_CODE_HERE__11_____`:

Then answer the following question:

12. Explain why the gradient expression uses `(y_predicted - y)` for binary cross-entropy with sigmoid.

---

## 中文翻译

## 题目：逻辑回归的 fit 方法与内部 Sigmoid

我们正在使用 NumPy 从零实现二分类逻辑回归 `class MyOwnLogisticRegression`。实现为每个特征初始化一个权重，计算线性得分，应用内部 `_sigmoid` 辅助函数，并通过梯度下降更新参数。

填写下方代码骨架中的空白处。

（代码骨架同上）

然后回答以下问题：

12. 解释为什么对于使用 sigmoid 的二元交叉熵，梯度表达式使用 `(y_predicted - y)`。

---

## 标准解答

### 填空答案

- `____YOUR_CODE_HERE__1_____`: `1 / (1 + np.exp(-z))`
- `____YOUR_CODE_HERE__2_____`: `n_features`
- `____YOUR_CODE_HERE__3_____`: `0`
- `____YOUR_CODE_HERE__4_____`: `X`
- `____YOUR_CODE_HERE__5_____`: `self.weights`
- `____YOUR_CODE_HERE__6_____`: `linear_model`
- `____YOUR_CODE_HERE__7_____`: `X.T`
- `____YOUR_CODE_HERE__8_____`: `y_predicted`
- `____YOUR_CODE_HERE__9_____`: `y_predicted`
- `____YOUR_CODE_HERE__10_____`: `dw`
- `____YOUR_CODE_HERE__11_____`: `db`

---

### 完整代码（含逐行中文注释）

```python
class MyOwnLogisticRegression:
    def __init__(self, learning_rate=0.001, n_iters=1000):
        self.lr = learning_rate          # 存储学习率 η，控制每步参数更新的幅度
        self.n_iters = n_iters           # 存储最大迭代轮数，决定梯度下降循环次数
        self.weights = None              # 权重向量，训练前为 None，fit 后形状为 (n_features,)
        self.bias = None                 # 偏置标量，训练前为 None，fit 后为浮点数

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))     # sigmoid 函数：σ(z) = 1/(1+e^{-z})，将实数映射到 (0,1)

    def fit(self, X, y):
        n_samples, n_features = X.shape  # 解包 X 的形状，获取样本数 n 和特征数 d
        self.weights = np.zeros(n_features)  # 初始化权重为零向量，形状 (n_features,)，即每个特征一个权重
        self.bias = 0                    # 初始化偏置为标量 0

        for _ in range(self.n_iters):   # 进行 n_iters 轮梯度下降，每轮遍历全部训练数据
            linear_model = np.dot(X, self.weights) + self.bias
            # 前向传播：计算线性得分 z = XW + b，形状 (n_samples,)

            y_predicted = self._sigmoid(linear_model)
            # 将线性得分通过 sigmoid 转为概率 ŷ，形状 (n_samples,)，元素范围 (0,1)

            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            # 计算权重的梯度 dW = (1/n) * X^T (ŷ - y)
            # X.T 形状 (n_features, n_samples)；(y_predicted - y) 形状 (n_samples,)；结果 dw 形状 (n_features,)

            db = (1 / n_samples) * np.sum(y_predicted - y)
            # 计算偏置的梯度 db = (1/n) * Σ(ŷ_i - y_i)，对所有样本误差求和再平均，结果为标量

            self.weights -= self.lr * dw
            # 更新权重：W ← W - η * dW（原地减法，等价于 self.weights = self.weights - self.lr * dw）

            self.bias -= self.lr * db
            # 更新偏置：b ← b - η * db（原地减法）
```

---

### 第12题：为什么梯度表达式使用 `(y_predicted - y)`？

**完整的数学推导：**

设单样本 BCE 损失为：

$$\ell = -\left[y \log(\hat{y}) + (1-y)\log(1-\hat{y})\right]$$

其中 $\hat{y} = \sigma(z) = \sigma(xW + b)$。

对权重 $W$ 求梯度，应用链式法则：

$$\frac{\partial \ell}{\partial W} = \frac{\partial \ell}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial W}$$

**逐步计算各项：**

**第一步：** $\dfrac{\partial \ell}{\partial \hat{y}}$（BCE 对 $\hat{y}$ 求导）

$$\frac{\partial \ell}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}}$$

**第二步：** $\dfrac{\partial \hat{y}}{\partial z}$（sigmoid 对 $z$ 求导）

sigmoid 导数的关键性质：

$$\sigma'(z) = \sigma(z)(1 - \sigma(z)) = \hat{y}(1 - \hat{y})$$

**第三步：** 将两步结合（奇妙的化简）：

$$\frac{\partial \ell}{\partial z} = \frac{\partial \ell}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} = \left(-\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}}\right) \cdot \hat{y}(1-\hat{y})$$

展开：

$$= -y(1-\hat{y}) + (1-y)\hat{y}$$

$$= -y + y\hat{y} + \hat{y} - y\hat{y}$$

$$= \hat{y} - y$$

$$\boxed{\frac{\partial \ell}{\partial z} = \hat{y} - y}$$

**第四步：** $\dfrac{\partial z}{\partial W} = x^T$，因此：

$$\frac{\partial \ell}{\partial W} = x^T (\hat{y} - y)$$

批量版本（$n$ 个样本）：

$$\frac{\partial \mathcal{L}}{\partial W} = \frac{1}{n} X^T (\hat{y} - y)$$

**化简的关键洞察：**

BCE 损失中 $-y/\hat{y}$ 的分母 $\hat{y}$ 与 sigmoid 导数的分子 $\hat{y}$ **完全抵消**，同样 $(1-y)/(1-\hat{y})$ 的分母 $(1-\hat{y})$ 与 sigmoid 导数的 $(1-\hat{y})$ 也完全抵消。这种"天作之合"是 BCE 损失与 sigmoid 激活函数配对使用的重要原因之一：

1. **梯度公式极其简洁**：最终梯度 $(\hat{y} - y)$ 只是预测概率与真实标签的差值，形式与线性回归的 MSE 梯度类似。
2. **消除了梯度消失**：sigmoid 导数 $\hat{y}(1-\hat{y})$ 在饱和区趋近 0，但它被分母完全抵消，梯度不受此影响，训练稳定高效。
3. **直觉清晰**：当 $\hat{y} \approx y$ 时，梯度 $\approx 0$（参数几乎不变）；当 $\hat{y}$ 远离 $y$ 时，梯度较大（快速修正）。
