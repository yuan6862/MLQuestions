## Question: L1 and L2 Regularization Formulas

Regularization adds a penalty to the loss to discourage overly complex models. Let $W_j$ denote a weight parameter and $\lambda$ denote regularization strength.

1. Write a regularized objective using an empirical loss $\mathcal{L}_{train}(W)$ plus an L1 penalty.
2. Write a regularized objective using $\mathcal{L}_{train}(W)$ plus an L2 penalty. Explain the role of $\lambda$.
3. What happens when $\lambda=0$? What can happen when $\lambda$ is extremely large?
4. Explain why regularization can improve validation performance even if it increases training loss.

---

## 中文翻译

**问题：L1 和 L2 正则化公式**

正则化向损失函数添加一个惩罚项，以阻止过于复杂的模型。设 $W_j$ 表示某个权重参数，$\lambda$ 表示正则化强度。

1. 写出使用经验损失 $\mathcal{L}_{train}(W)$ 加上 L1 惩罚项的正则化目标函数。
2. 写出使用 $\mathcal{L}_{train}(W)$ 加上 L2 惩罚项的正则化目标函数。解释 $\lambda$ 的作用。
3. 当 $\lambda=0$ 时会发生什么？当 $\lambda$ 极大时可能发生什么？
4. 解释为什么正则化即使增加了训练损失，也能改善验证性能。

---

## 标准解答

### 第1题：带 L1 惩罚的正则化目标函数

$$\boxed{\mathcal{L}_{total}(W) = \mathcal{L}_{train}(W) + \lambda \sum_j |W_j|}$$

- $\mathcal{L}_{train}(W)$：经验损失（数据损失），衡量模型对训练数据的拟合程度，如均方误差或交叉熵；
- $\lambda \sum_j |W_j|$：L1 惩罚项（也称 Lasso 惩罚），对所有权重的绝对值之和施加惩罚；
- $|W_j|$：第 $j$ 个权重的绝对值；
- L1 正则化倾向于产生稀疏解（部分权重精确为零），相当于进行特征选择。

### 第2题：带 L2 惩罚的正则化目标函数及 $\lambda$ 的作用

$$\boxed{\mathcal{L}_{total}(W) = \mathcal{L}_{train}(W) + \lambda \sum_j W_j^2}$$

（有些版本写作 $\mathcal{L}_{train}(W) + \frac{\lambda}{2} \sum_j W_j^2$，系数 $1/2$ 使得梯度计算更简洁，但不影响正则化行为。）

**$\lambda$ 的作用——正则化强度的控制旋钮：**

$\lambda > 0$ 是一个**超参数**，决定了数据拟合项与复杂度惩罚项之间的相对权重：

| $\lambda$ 值 | 效果 |
|-------------|------|
| $\lambda = 0$ | 无正则化，完全以最小化训练损失为目标 |
| $\lambda$ 较小 | 轻微惩罚，允许大权重，模型仍可较好拟合训练数据 |
| $\lambda$ 适中 | 平衡拟合与泛化，是通常通过交叉验证寻找的最优值 |
| $\lambda$ 很大 | 强力惩罚大权重，权重被压缩到接近零，模型趋向欠拟合 |

直观上，$\lambda$ 越大，模型越"保守"，权重越小，越不容易过拟合，但也越可能欠拟合。

在梯度更新中，L2 正则化带来的梯度贡献为 $2\lambda W_j$，每次更新权重时会额外减去 $2\lambda W_j \cdot \eta$，相当于在更新前将权重乘以 $(1 - 2\lambda\eta)$，这就是为什么 L2 正则化也被称为**权重衰减（Weight Decay）**。

### 第3题：$\lambda = 0$ 和 $\lambda$ 极大时的行为

**当 $\lambda = 0$ 时（无正则化）：**

正则化项为零，目标函数退化为纯经验损失：
$$\mathcal{L}_{total}(W) = \mathcal{L}_{train}(W)$$

- 优化器仅以最小化训练损失为唯一目标；
- 权重没有任何约束，可以增长到任意大小；
- 对于表达能力足够强的模型（如深度神经网络），往往会**严重过拟合**：模型记住训练集的细节，在训练集上表现接近完美，但在新数据上表现较差；
- 泛化差距（训练损失 vs 验证损失）可能非常大。

**当 $\lambda$ 极大时（$\lambda \to \infty$）：**

惩罚项主导目标函数：

- **L2 极限**：为了最小化 $\lambda \sum_j W_j^2$，优化器将所有权重压缩趋向零（$W_j \to 0$）。模型几乎失去所有学习到的参数，退化为一个极度简单的模型（如仅预测训练集均值），产生严重的**欠拟合**（高偏差）；
- **L1 极限**：权重被精确推到零，模型同样完全欠拟合；
- 训练损失和验证损失都会升高（模型太简单，连基本规律都学不了）；
- 结论：过大的 $\lambda$ 使模型从过拟合端跳到欠拟合端，两个极端都不可取，需要通过超参数搜索找到合适的 $\lambda$。

### 第4题：正则化为何在增加训练损失的同时改善验证性能

**根本原因：过拟合时，降低方差的收益大于增加偏差的代价**

**过拟合的本质问题：**

未加正则化的复杂模型（如深度神经网络）在训练集上会拟合每一个数据点，包括：
- 真实的数据规律（signal）——这是有用的
- 测量噪声和随机误差（noise）——这是有害的
- 训练集中的偶然特征和异常点——无法泛化

这导致训练损失极低，但模型对噪声极度敏感，在新数据上表现差（高方差）。

**正则化的双重效果：**

1. **增加了训练损失**：正则化惩罚大权重，使得模型在拟合训练数据时受到约束，不能对每个训练样本完美拟合。训练损失因此比无正则化时略高——这是正常且预期的代价。

2. **降低了验证损失**（改善泛化）：
   - 权重被压制在较小的范围内，模型函数更平滑，对输入的微小变化不敏感；
   - 模型被迫忽略训练数据中的噪声特征，集中学习那些在多个样本中一致出现的真实规律；
   - 这些简单、平滑的规律对来自相同分布的新数据同样适用，验证性能因此提升。

**偏差-方差权衡的视角：**

- 无正则化：偏差低（完美拟合训练数据），方差高（对噪声过敏）→ 训练误差低，验证误差高；
- 加正则化：偏差略增（训练损失上升），方差显著降低（对噪声不敏感）→ 训练误差略高，验证误差降低；
- 在过拟合区域，方差是主导问题，因此正则化带来的方差减少远大于偏差增加，总体使验证误差下降。

**一个直觉类比：**

正则化就像给模型施加"奥卡姆剃刀"原则：在能解释训练数据的模型中，选择最简单的那个。简单的模型虽然在已知样本上不能做到完美，但其背后的规律更可能是真实的，在新样本上同样有效。
