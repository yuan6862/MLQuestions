## Question: Logistic Regression Predict Method

We are implementing binary logistic regression `class MyOwnLogisticRegression` from scratch with NumPy. The model first computes a linear score, then calls its internal `_sigmoid` helper, and finally converts probabilities into class labels.

Fill in the `____YOUR_CODE_HERE__N_____` blanks in the `predict` method below.

```python
def predict(self, X):
    linear_model = np.dot(____YOUR_CODE_HERE__1_____, ____YOUR_CODE_HERE__2_____) + self.bias
    y_predicted = self._sigmoid(____YOUR_CODE_HERE__3_____)
    y_predicted_cls = [1 if i > 0.5 else 0 for i in ____YOUR_CODE_HERE__4_____]
    return np.array(____YOUR_CODE_HERE__5_____)
```

Your answer goes here, after the `:`:

- `____YOUR_CODE_HERE__1_____`:
- `____YOUR_CODE_HERE__2_____`:
- `____YOUR_CODE_HERE__3_____`:
- `____YOUR_CODE_HERE__4_____`:
- `____YOUR_CODE_HERE__5_____`:

Then answer the following short questions:

1. What is the difference between `linear_model`, `y_predicted`, and `y_predicted_cls`?
2. Why does this implementation call `self._sigmoid(...)` rather than a public `sigmoid(...)` method?
3. For probabilities `[0.2, 0.5, 0.8]`, what class labels does the shown threshold rule return? Explain the role of the strict `>` sign.

---

## 中文翻译

## 题目：逻辑回归的预测方法

我们正在使用 NumPy 从零实现二分类逻辑回归 `class MyOwnLogisticRegression`。模型首先计算线性得分，然后调用内部的 `_sigmoid` 辅助函数，最后将概率转换为类别标签。

填写下方 `predict` 方法中的空白处。

（代码同上）

然后回答以下简短问题：

1. `linear_model`、`y_predicted` 和 `y_predicted_cls` 之间有什么区别？
2. 为什么此实现调用 `self._sigmoid(...)` 而不是公共的 `sigmoid(...)` 方法？
3. 对于概率列表 `[0.2, 0.5, 0.8]`，所示的阈值规则返回哪些类别标签？解释严格大于号 `>` 的作用。

---

## 标准解答

### 填空答案

- `____YOUR_CODE_HERE__1_____`: `X`
- `____YOUR_CODE_HERE__2_____`: `self.weights`
- `____YOUR_CODE_HERE__3_____`: `linear_model`
- `____YOUR_CODE_HERE__4_____`: `y_predicted`
- `____YOUR_CODE_HERE__5_____`: `y_predicted_cls`

---

### 完整代码（含逐行中文注释）

```python
def predict(self, X):
    linear_model = np.dot(X, self.weights) + self.bias
    # 计算线性得分 z = XW + b：使用训练好的 self.weights 和 self.bias
    # X 形状 (n_samples, n_features)，self.weights 形状 (n_features,)，结果形状 (n_samples,)

    y_predicted = self._sigmoid(linear_model)
    # 将线性得分通过 sigmoid 转换为预测概率 ŷ = σ(z)，每个元素在 (0,1) 之间
    # 调用内部私有方法 _sigmoid，而非外部公开接口

    y_predicted_cls = [1 if i > 0.5 else 0 for i in y_predicted]
    # 用列表推导式将概率转换为类别标签：概率严格大于 0.5 则预测为 1，否则为 0
    # 严格大于号 > 意味着恰好等于 0.5 时预测为 0（即 0.5 属于类别 0 的决策区域）

    return np.array(y_predicted_cls)
    # 将 Python 列表转换为 NumPy 整数数组并返回，方便后续计算（如准确率评估）
```

---

### 简答题

#### 问题 1：三个变量之间的区别

| 变量 | 数据类型 | 值域 | 含义 |
|------|----------|------|------|
| `linear_model` | NumPy 数组，浮点数 | $(-\infty, +\infty)$ | 线性得分 $z = XW + b$，是模型的"原始输出"，还不具备概率意义 |
| `y_predicted` | NumPy 数组，浮点数 | $(0, 1)$ | sigmoid 变换后的预测概率 $\hat{y} = \sigma(z)$，表示属于类别 1 的概率估计 |
| `y_predicted_cls` | Python 列表，整数 | $\{0, 1\}$ | 经过阈值判断后的离散类别标签，是最终的分类决策结果 |

三者的转换关系：$z \xrightarrow{\sigma(\cdot)} \hat{y} \xrightarrow{\text{threshold}} \text{class label}$

---

#### 问题 2：为什么调用 `self._sigmoid` 而非公共 `sigmoid`？

在 Python 中，以单下划线 `_` 开头的方法（如 `_sigmoid`）是一种约定，表示**私有/内部方法**，意味着：

1. **封装性（Encapsulation）**：`_sigmoid` 是类的内部实现细节，只供类内部的 `fit` 和 `predict` 方法使用。外部代码不应直接调用它。这遵循了面向对象编程的封装原则——隐藏实现细节，只暴露必要的公共接口（如 `fit`、`predict`）。

2. **接口稳定性**：将 sigmoid 设计为私有方法，将来如果需要修改内部实现（例如使用数值稳定的版本），不会影响外部 API。

3. **命名空间清洁**：不在公共接口中暴露工具函数，保持类的 API 简洁。

**总结：** `_sigmoid` 是"属于这个类内部使用的工具函数"，加下划线是 Python 社区的惯用信号，不强制私有（Python 没有真正的 private），但传达了"请不要从外部直接调用"的意图。

---

#### 问题 3：`[0.2, 0.5, 0.8]` 的类别标签及严格 `>` 的作用

**逐个判断：**

- $\hat{y} = 0.2$：$0.2 > 0.5$？**否** → 类别 **0**
- $\hat{y} = 0.5$：$0.5 > 0.5$？**否**（等于不是严格大于）→ 类别 **0**
- $\hat{y} = 0.8$：$0.8 > 0.5$？**是** → 类别 **1**

**返回类别标签：** `[0, 0, 1]`

**严格大于号 `>` 的作用：**

当概率恰好等于阈值 0.5 时（即 $z = 0$，模型对两类完全无把握），严格大于号将其划入类别 **0**（而非类别 1）。这是一种在"平局"时默认选择负类的惯例。

实际上，概率恰好等于 0.5 的情况极少（浮点数精度下几乎不会发生），但这一规则的明确性保证了代码的确定性行为。若将 `>` 改为 `>=`，则 $\hat{y} = 0.5$ 时会预测类别 1，两种选择在实践中几乎没有区别，但保持一致性很重要。
