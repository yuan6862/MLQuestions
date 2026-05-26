## Question: Compare Linear and Logistic Regression Code From Scratch

We have already implemented `class MyOwnLinearRegression` from scratch with NumPy. Now we want to adapt the same general training structure to binary logistic regression. In both cases, the model stores `self.weights`, stores `self.bias`, loops for several gradient descent iterations, computes predictions, computes gradients, and updates parameters.

However, logistic regression is for classification. After computing the linear score

$$
z=XW+\mathbf{1}b,
$$

we pass the score through the sigmoid function to obtain a probability:

$$
\hat y = \sigma(z)=\frac{1}{1+e^{-z}}.
$$

Fill in the `____YOUR_CODE_HERE__N_____` blanks in the logistic regression fragment below.

```python
linear_model = np.dot(____YOUR_CODE_HERE__1_____, ____YOUR_CODE_HERE__2_____) + self.bias
y_predicted = self._sigmoid(____YOUR_CODE_HERE__3_____)

dw = (1 / n_samples) * np.dot(____YOUR_CODE_HERE__4_____, (____YOUR_CODE_HERE__5_____ - y))
db = (1 / n_samples) * np.sum(____YOUR_CODE_HERE__6_____ - y)

self.weights = self.weights - self.lr * ____YOUR_CODE_HERE__7_____
self.bias = self.bias - self.lr * ____YOUR_CODE_HERE__8_____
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

Then answer the following short questions:

1. Name two things that stay almost the same when moving from linear regression code to logistic regression code.
2. Name two things that must change when moving from linear regression to logistic regression.
3. Explain why logistic regression outputs a probability before returning a class label, and why the final `predict` function usually returns class labels.

---

## 中文翻译

## 题目：对比线性回归与逻辑回归的从零实现代码

我们已经用 NumPy 从零实现了 `class MyOwnLinearRegression`。现在我们想将相同的总体训练结构调整用于二分类逻辑回归。两种情况下，模型都存储 `self.weights`、存储 `self.bias`、循环若干轮梯度下降、计算预测值、计算梯度、更新参数。

然而，逻辑回归用于分类。在计算线性得分之后，我们将得分通过 sigmoid 函数转换为概率。

填写下方逻辑回归代码片段中的空白处。

（代码片段同上）

然后回答以下简短问题：

1. 列出从线性回归代码过渡到逻辑回归代码时，几乎保持不变的两件事。
2. 列出从线性回归过渡到逻辑回归时，必须改变的两件事。
3. 解释为什么逻辑回归在返回类别标签之前先输出概率，以及为什么最终的 `predict` 函数通常返回类别标签。

---

## 标准解答

### 填空答案

- `____YOUR_CODE_HERE__1_____`: `X`
- `____YOUR_CODE_HERE__2_____`: `self.weights`
- `____YOUR_CODE_HERE__3_____`: `linear_model`
- `____YOUR_CODE_HERE__4_____`: `X.T`
- `____YOUR_CODE_HERE__5_____`: `y_predicted`
- `____YOUR_CODE_HERE__6_____`: `y_predicted`
- `____YOUR_CODE_HERE__7_____`: `dw`
- `____YOUR_CODE_HERE__8_____`: `db`

---

### 完整代码（含逐行中文注释）

```python
linear_model = np.dot(X, self.weights) + self.bias
# 计算线性得分 z = XW + b：X 形状 (n, d)，weights 形状 (d,)，结果形状 (n,)

y_predicted = self._sigmoid(linear_model)
# 将线性得分通过 sigmoid 映射到 (0,1) 区间，得到每个样本属于类别 1 的预测概率

dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
# 计算权重梯度 dW = (1/n) * X^T (ŷ - y)
# X.T 形状 (d, n)，(y_predicted - y) 形状 (n,)，结果 dw 形状 (d,)

db = (1 / n_samples) * np.sum(y_predicted - y)
# 计算偏置梯度 db = (1/n) * Σ(ŷ_i - y_i)，对所有样本的误差求和后取平均，结果为标量

self.weights = self.weights - self.lr * dw
# 梯度下降更新权重：W ← W - η * dW，沿梯度反方向移动以最小化损失

self.bias = self.bias - self.lr * db
# 梯度下降更新偏置：b ← b - η * db，同样沿梯度反方向更新偏置
```

---

### 简答题

#### 问题 1：从线性回归过渡到逻辑回归时几乎保持不变的两件事

1. **整体训练循环结构**：两者都使用相同的梯度下降迭代框架——在 `for _ in range(self.n_iters)` 循环中依次"前向计算预测 → 计算梯度 → 更新参数"。

2. **参数更新规则与初始化**：两者都将 `self.weights` 初始化为 `np.zeros(n_features)`，将 `self.bias` 初始化为 0，并都使用相同形式的梯度下降更新规则 `self.weights -= self.lr * dw` 和 `self.bias -= self.lr * db`。

---

#### 问题 2：从线性回归过渡到逻辑回归时必须改变的两件事

1. **预测计算方式（激活函数）**：
   - 线性回归：`y_predicted = np.dot(X, self.weights) + self.bias`（直接输出线性值，无激活函数）
   - 逻辑回归：先计算 `linear_model`，再通过 `self._sigmoid(linear_model)` 转换为概率

2. **损失函数及其对应的梯度公式**：
   - 线性回归使用 MSE 损失，梯度为 `dw = (2/n) * X.T @ (y_predicted - y)`（含因子 2）
   - 逻辑回归使用 BCE 损失，梯度为 `dw = (1/n) * X.T @ (y_predicted - y)`（无因子 2，且 `y_predicted` 是概率而非线性值）

---

#### 问题 3：为什么先输出概率，再返回类别标签？

**为什么先输出概率：**

逻辑回归的本质是一个**概率分类器**，它通过 sigmoid 函数将线性得分转化为属于某类的概率估计。概率值 $\hat{y} \in (0,1)$ 携带了丰富的信息：不仅告诉我们预测哪个类，还告诉我们**预测有多确定**（例如 0.51 和 0.99 都预测类别 1，但置信度差异巨大）。此外，梯度计算需要使用概率值而非类别标签，所以中间概率输出是训练必需的。

**为什么最终 `predict` 返回类别标签：**

在实际应用中，用户（或下游系统）通常需要**明确的决策**（"是"或"否"），而不是一个浮点数概率。`predict` 通过将概率与阈值（默认 0.5）比较，将连续概率转换为离散的类别标签 0 或 1，使模型的输出可以直接用于分类任务、准确率评估等场景。若需要概率值，可以另外提供 `predict_proba` 方法。
