## Question: Probability, Threshold, and Business Meaning

A logistic regression model predicts whether a user will buy a product. The output is

$$
\hat{y}=P(y=1\mid x),
$$

where class 1 means "will buy".

1. If $\hat{y}=0.8$, explain the meaning in one sentence; then state the predicted class using threshold 0.5 and threshold 0.9.
2. Explain why changing the threshold changes the decision rule but does not change the trained logistic regression probability model.
3. Draw a number line from 0 to 1 showing probabilities, thresholds 0.5 and 0.9, and the class 0/class 1 decision regions for each threshold.
4. In an application where false positives are very expensive, would you prefer a higher or lower threshold for predicting class 1? Explain briefly.

## Question: Link to the Decision Boundary

For two features, the model is

$$
\hat{y}=\sigma(w_1x_1+w_2x_2+b).
$$

1. If the threshold is 0.5, what equation defines the decision boundary?
2. If the threshold is changed to $t$, where $0<t<1$, the boundary satisfies $\sigma(z)=t$. Explain whether the boundary is still a line in the $(x_1,x_2)$ plane.
3. For threshold $t=0.5$, why is the boundary especially simple?

---

## 中文翻译

## 题目一：概率、阈值与业务含义

一个逻辑回归模型预测用户是否会购买某产品。输出为

$$
\hat{y}=P(y=1\mid x),
$$

其中类别 1 表示"会购买"。

1. 如果 $\hat{y}=0.8$，用一句话解释其含义；然后分别用阈值 0.5 和阈值 0.9 给出预测类别。
2. 解释为什么改变阈值会改变决策规则，但不会改变已训练的逻辑回归概率模型。
3. 画一条从 0 到 1 的数轴，显示概率值、阈值 0.5 和 0.9，以及每个阈值下的类别 0/类别 1 决策区域。
4. 在假阳性代价非常高的应用中，预测类别 1 时应选择更高还是更低的阈值？简要解释。

## 题目二：与决策边界的联系

对于两个特征的模型：

$$
\hat{y}=\sigma(w_1x_1+w_2x_2+b).
$$

1. 如果阈值为 0.5，决策边界由什么方程定义？
2. 如果阈值改为 $t$（$0<t<1$），边界满足 $\sigma(z)=t$。解释该边界在 $(x_1,x_2)$ 平面上是否仍然是一条直线。
3. 对于阈值 $t=0.5$，为什么边界特别简单？

---

## 标准解答

### 题目一解答

#### 第1题：$\hat{y}=0.8$ 的含义与预测类别

**一句话含义：**

$\hat{y}=0.8$ 表示根据该用户的特征数据，模型估计该用户购买产品的概率为 80%。

**使用不同阈值的预测类别：**

- **阈值 0.5：** $\hat{y}=0.8 > 0.5$，预测为**类别 1**（"会购买"）
- **阈值 0.9：** $\hat{y}=0.8 < 0.9$，预测为**类别 0**（"不会购买"）

同一个概率输出，不同的阈值得出不同的最终决策，体现了阈值选择的重要性。

---

#### 第2题：阈值改变决策规则但不改变概率模型

**逻辑回归的两个独立阶段：**

1. **训练阶段（学习概率模型）：** 通过梯度下降最小化 BCE 损失，优化权重 $W$ 和偏置 $b$，使模型输出 $\hat{y} = \sigma(xW+b)$ 尽可能准确地反映真实概率。**这个阶段与阈值无关。**

2. **预测阶段（应用决策规则）：** 将训练好的概率估计 $\hat{y}$ 与阈值 $t$ 比较，得出类别标签。

**改变阈值只影响第2步：** 阈值决定"多大概率才算预测为正类"，但模型已经训练完毕，$W$ 和 $b$ 不变，$\hat{y}$ 的计算方式也不变。阈值是一个**后处理参数**，可以在不重新训练模型的情况下随时调整，以适应不同的业务需求（如改变召回率/精确率的权衡）。

---

#### 第3题：数轴示意图

```
概率值：
0                  0.5              0.9              1
|──────────────────|────────────────|────────────────|

阈值 0.5:
[←────── 类别 0 ──────→|←──────── 类别 1 ──────────→]
 0                    0.5                            1

阈值 0.9:
[←──────────────── 类别 0 ───────────────→|← 类别 1 →]
 0                                        0.9        1

示例点 ŷ=0.8 标注：
0                  0.5         0.8  0.9              1
|──────────────────|───────────*────|────────────────|
                               ↑
                       阈值0.5→类别1
                       阈值0.9→类别0
```

**说明：** 阈值越高，被预测为类别 1（"会购买"）的概率区间越窄，即模型需要更高的置信度才会预测正类。

---

#### 第4题：假阳性代价高时应选更高阈值

**应选择更高的阈值。**

**原因：**

- **假阳性（False Positive）**：真实不会购买（$y=0$），但模型预测"会购买"（$\hat{y}=1$）。
  - 代价：例如发送了昂贵的优惠券或进行了成本很高的销售跟进，结果用户没有购买，浪费了资源。

- **提高阈值的效果：** 例如从 0.5 提高到 0.8，只有当模型有至少 80% 的置信度时才预测"会购买"，大大减少了将低置信度案例误判为正类的情况，从而降低假阳性率。

- **代价：** 同时，更高的阈值会增加**假阴性**（真实会购买但未被识别），损失了一些潜在销售机会。这是精确率（Precision）与召回率（Recall）的权衡。

**总结：** 假阳性代价高 → 需要高精确率 → 选择**更高阈值**。

---

### 题目二解答

#### 第1题：阈值 0.5 时的决策边界

令 $\hat{y} = 0.5$，即 $\sigma(z) = 0.5$，解得 $z = 0$：

$$\boxed{w_1 x_1 + w_2 x_2 + b = 0}$$

---

#### 第2题：改变阈值后边界是否仍是直线

**仍然是一条直线。**

**推导：**

当阈值为 $t$（$0 < t < 1$）时，边界满足 $\sigma(z) = t$。

解 sigmoid 方程：

$$\frac{1}{1+e^{-z}} = t \implies e^{-z} = \frac{1-t}{t} \implies z = \ln\left(\frac{t}{1-t}\right) = \text{logit}(t)$$

令 $c = \text{logit}(t) = \ln\!\left(\dfrac{t}{1-t}\right)$（一个常数），则边界满足：

$$w_1 x_1 + w_2 x_2 + b = c$$

即：

$$w_1 x_1 + w_2 x_2 + (b - c) = 0$$

这仍然是 $(x_1, x_2)$ 平面上的**一条直线**，只是直线的截距发生了偏移（等价于将偏置从 $b$ 改为 $b - c$）。改变阈值本质上是**平移了决策边界**，但边界的线性性质不变。

---

#### 第3题：$t=0.5$ 时边界特别简单的原因

当 $t = 0.5$ 时：

$$\text{logit}(0.5) = \ln\!\left(\frac{0.5}{1-0.5}\right) = \ln(1) = 0$$

因此偏移量 $c = 0$，边界方程为：

$$w_1 x_1 + w_2 x_2 + b = 0$$

**特别简单的原因：**

1. **无需计算 logit 偏移**：$c = 0$，边界方程就是原始线性得分等于零，形式最简洁。
2. **对应 sigmoid 的对称中点**：$\sigma(0) = 0.5$，sigmoid 函数关于点 $(0, 0.5)$ 具有对称性，$z=0$ 自然成为两个类别的等概率分界线。
3. **最优性（类先验均等时）**：当两类先验概率相等时，$t=0.5$ 是贝叶斯最优决策边界。
