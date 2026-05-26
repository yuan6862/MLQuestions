## Question: Logistic Regression from Scratch

We are implementing binary logistic regression `class MyOwnLogisticRegression` from scratch with NumPy. The model receives a feature matrix `X` with shape `(n_samples, n_features)` and a binary target vector `y` with values in `{0, 1}`. First we compute the linear score

$$
z=XW+\mathbf{1}b,
$$

then we convert it to a probability with the sigmoid function

$$
\sigma(z)=\frac{1}{1+e^{-z}}.
$$

Fill in the `____YOUR_CODE_HERE__N_____` blanks in the code skeleton below.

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

            dw = (1 / n_samples) * np.dot(____YOUR_CODE_HERE__7_____, (y_predicted - y))
            db = (1 / n_samples) * np.sum(____YOUR_CODE_HERE__8_____)

            self.weights = self.weights - self.lr * ____YOUR_CODE_HERE__9_____
            self.bias = self.bias - self.lr * ____YOUR_CODE_HERE__10_____

    def predict(self, X):
        linear_model = np.dot(____YOUR_CODE_HERE__11_____, ____YOUR_CODE_HERE__12_____) + self.bias
        y_predicted = self._sigmoid(____YOUR_CODE_HERE__13_____)
        y_predicted_cls = [1 if i > 0.5 else 0 for i in ____YOUR_CODE_HERE__14_____]
        return np.array(y_predicted_cls)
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
- `____YOUR_CODE_HERE__12_____`:
- `____YOUR_CODE_HERE__13_____`:
- `____YOUR_CODE_HERE__14_____`:

Then answer the following short questions:

1. Why does logistic regression need the sigmoid function after the linear score, and what does `y_predicted` mean before it is converted into class labels?
2. Why is the gradient coefficient `(1 / n_samples)` here instead of `(2 / n_samples)` as in the usual MSE formula for linear regression?
3. What probability threshold is used in this `predict` function?

---

## 中文翻译

## 题目：从零实现逻辑回归

我们正在使用 NumPy 从零实现二分类逻辑回归 `class MyOwnLogisticRegression`。模型接收形状为 `(n_samples, n_features)` 的特征矩阵 `X` 和值在 `{0, 1}` 中的二元目标向量 `y`。首先计算线性得分

$$
z=XW+\mathbf{1}b,
$$

然后用 sigmoid 函数将其转换为概率：

$$
\sigma(z)=\frac{1}{1+e^{-z}}.
$$

填写下方代码骨架中的 `____YOUR_CODE_HERE__N_____` 空白处。

（代码骨架同上）

然后回答以下简短问题：

1. 为什么逻辑回归在线性得分之后需要 sigmoid 函数？`y_predicted` 在转换为类别标签之前代表什么？
2. 为什么梯度系数是 `(1 / n_samples)` 而不是线性回归 MSE 公式中的 `(2 / n_samples)`？
3. 该 `predict` 函数使用什么概率阈值？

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
- `____YOUR_CODE_HERE__8_____`: `y_predicted - y`
- `____YOUR_CODE_HERE__9_____`: `dw`
- `____YOUR_CODE_HERE__10_____`: `db`
- `____YOUR_CODE_HERE__11_____`: `X`
- `____YOUR_CODE_HERE__12_____`: `self.weights`
- `____YOUR_CODE_HERE__13_____`: `linear_model`
- `____YOUR_CODE_HERE__14_____`: `y_predicted`

---

### 完整代码（含逐行中文注释）

```python
class MyOwnLogisticRegression:
    def __init__(self, learning_rate=0.001, n_iters=1000):
        self.lr = learning_rate          # 存储学习率，控制每次参数更新的步长大小
        self.n_iters = n_iters           # 存储迭代次数，即梯度下降循环的轮数
        self.weights = None              # 初始化权重为 None，将在 fit 中根据特征数量分配
        self.bias = None                 # 初始化偏置为 None，将在 fit 中设为 0

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))     # 计算 sigmoid 函数：σ(z) = 1/(1+e^{-z})，将任意实数映射到 (0,1)

    def fit(self, X, y):
        n_samples, n_features = X.shape  # 从 X 的形状中提取样本数 n 和特征数 d
        self.weights = np.zeros(n_features)  # 将权重向量初始化为全零，形状为 (n_features,)
        self.bias = 0                    # 将偏置初始化为标量 0

        for _ in range(self.n_iters):   # 循环进行 n_iters 轮梯度下降
            linear_model = np.dot(X, self.weights) + self.bias
            # 计算线性得分 z = XW + b，结果形状为 (n_samples,)

            y_predicted = self._sigmoid(linear_model)
            # 将线性得分通过 sigmoid 函数转换为预测概率，结果形状为 (n_samples,)

            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            # 计算权重梯度：dW = (1/n) * X^T (ŷ - y)，形状为 (n_features,)
            # X.T 形状 (n_features, n_samples)，(y_predicted - y) 形状 (n_samples,)

            db = (1 / n_samples) * np.sum(y_predicted - y)
            # 计算偏置梯度：db = (1/n) * Σ(ŷ_i - y_i)，对所有样本误差求平均

            self.weights = self.weights - self.lr * dw
            # 使用梯度下降更新权重：W ← W - η * dW

            self.bias = self.bias - self.lr * db
            # 使用梯度下降更新偏置：b ← b - η * db

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        # 用训练好的权重计算线性得分 z = XW + b，形状为 (n_samples,)

        y_predicted = self._sigmoid(linear_model)
        # 将线性得分转换为预测概率，每个元素在 (0,1) 之间

        y_predicted_cls = [1 if i > 0.5 else 0 for i in y_predicted]
        # 用阈值 0.5 将概率转换为类别标签：概率 > 0.5 预测为 1，否则为 0

        return np.array(y_predicted_cls)
        # 将列表转换为 NumPy 数组并返回，元素为整数 0 或 1
```

---

### 简答题

#### 问题 1：为什么需要 sigmoid？`y_predicted` 代表什么？

**为什么需要 sigmoid：**

线性得分 $z = XW + b$ 的值域是整个实数轴 $(-\infty, +\infty)$，不能直接作为概率使用（概率必须在 $[0,1]$ 之间）。Sigmoid 函数将任意实数"压缩"到 $(0,1)$ 区间，将线性得分转换为可解释为概率的值。同时，sigmoid 引入了非线性，使模型能够以概率形式表达分类的不确定性。

**`y_predicted` 的含义：**

`y_predicted` 是模型估计的**属于类别 1 的概率** $\hat{y} = P(y=1 \mid x)$，是一个连续值，每个元素在 $(0,1)$ 之间。它还未经过阈值判断，不是最终的类别标签（0 或 1）。

---

#### 问题 2：梯度系数为什么是 $(1/n)$ 而不是 $(2/n)$？

**MSE 中出现 $2/n$ 的原因：**

MSE 损失为 $\mathcal{L} = \frac{1}{n}\sum(ŷ - y)^2$，对 $z$ 求导时产生因子 2（链式法则），所以梯度含 $2/n$。

**BCE 中系数是 $1/n$ 的原因：**

BCE 损失为 $\mathcal{L} = -\frac{1}{n}\sum[y\log\hat{y} + (1-y)\log(1-\hat{y})]$。

对 sigmoid + BCE 联合求导（利用 BCE 对 logit $z$ 的导数化简），最终梯度为：

$$\frac{\partial \mathcal{L}}{\partial W} = \frac{1}{n} X^T(\hat{y} - y)$$

这个化简结果中没有因子 2，系数直接是 $1/n$，因为 BCE 的微分形式本身不产生系数 2。

---

#### 问题 3：`predict` 中使用的概率阈值

使用的阈值是 **0.5**（严格大于，即 `> 0.5`）：
- 若 $\hat{y} > 0.5$，预测为类别 **1**
- 若 $\hat{y} \leq 0.5$，预测为类别 **0**

0.5 是默认的平衡阈值，对应 $z = 0$ 时的决策边界，在先验概率相等时是最优阈值。实际应用中可根据业务需求（如降低假阳性或假阴性的代价）调整此阈值。
