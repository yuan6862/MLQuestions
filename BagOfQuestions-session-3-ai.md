## Question: One-Hot Encoding for Categorical Input Features

A machine learning dataset contains three continuous numerical input features and one categorical input feature called `State`. The possible values for `State` are `New York`, `California`, and `Florida`. Because mathematical models require purely numeric input vectors, this categorical feature must be transformed using one-hot encoding.

1. Construct a reference table showing the exact one-hot encoded vector representation for each of the three distinct state values.
2. Given the 3 original numerical features, what is the total input dimension ($d_{\mathrm{in}}$) of the final processed feature matrix? For an input sample belonging to `California`, write out the full, combined input row vector $x$ using placeholders (e.g., $x_1, x_2, x_3$) for the numerical features followed by the explicit numeric values of the encoded state.
3. Explain why mapping these categorical states to single integer labels (such as `New York = 0`, `California = 1`, and `Florida = 2`) introduces an inappropriate inductive bias for a linear model.

---

## 中文翻译

## 问题：类别型输入特征的独热编码

一个机器学习数据集包含三个连续数值型输入特征和一个名为 `State`（州）的类别型输入特征。`State` 的可能取值为 `New York`（纽约）、`California`（加利福尼亚）和 `Florida`（佛罗里达）。由于数学模型需要纯数值型的输入向量，这个类别型特征必须使用独热编码进行转换。

1. 构建一个参考表，展示三个不同州值各自的精确独热编码向量表示。
2. 给定 3 个原始数值特征，最终处理后的特征矩阵的总输入维度 ($d_{\mathrm{in}}$) 是多少？对于一个属于 `California` 的输入样本，使用占位符（例如 $x_1, x_2, x_3$）表示数值特征，后跟编码后州的明确数值，写出完整的组合输入行向量 $x$。
3. 解释为什么将这些类别型州映射为单个整数标签（如 `New York = 0`、`California = 1`、`Florida = 2`）会给线性模型引入不恰当的归纳偏置。

---

## 标准解答

### 第 1 题：独热编码参考表

独热编码（One-Hot Encoding）为每个可能的类别分配一个长度等于类别总数的二进制向量，向量中对应该类别的位置为 1，其余位置为 0。

对于 3 个州（按顺序：New York, California, Florida），独热编码如下：

| 州名 | 编码向量 | 说明 |
|------|----------|------|
| New York | $[1, 0, 0]$ | 第 1 位为 1，表示"纽约" |
| California | $[0, 1, 0]$ | 第 2 位为 1，表示"加利福尼亚" |
| Florida | $[0, 0, 1]$ | 第 3 位为 1，表示"佛罗里达" |

**特点：**
- 每个向量恰好只有一个 1（"独热"即"只有一个热位"之意）
- 三个向量相互正交：$[1,0,0] \cdot [0,1,0] = 0$，表示类别之间没有数值上的距离关系
- 向量长度 = 类别数量 = 3

---

### 第 2 题：总输入维度与 California 的行向量

**总输入维度计算：**

- 原始数值特征：3 个（$x_1, x_2, x_3$）
- 独热编码 State 特征：3 位（对应 3 个州）
- **总维度：$d_{\mathrm{in}} = 3 + 3 = 6$**

**California 样本的完整输入行向量：**

California 的独热编码为 $[0, 1, 0]$，因此完整向量为：

$$x = [x_1,\ x_2,\ x_3,\ 0,\ 1,\ 0] \in \mathbb{R}^{1 \times 6}$$

其中：
- $x_1, x_2, x_3$：三个连续数值特征（保持原值，单位和量纲各异）
- $0, 1, 0$：State 特征的独热编码（固定为此模式当且仅当 State = California）

**说明：** 若某样本属于 New York，则向量为 $[x_1, x_2, x_3, 1, 0, 0]$；若属于 Florida，则为 $[x_1, x_2, x_3, 0, 0, 1]$。

---

### 第 3 题：整数标签引入的不恰当归纳偏置

**什么是归纳偏置（Inductive Bias）？**

归纳偏置是指模型对数据结构做出的隐含假设。整数编码 $\{0, 1, 2\}$ 会让模型隐含地假设类别之间存在数值上的顺序和距离关系。

**整数编码的问题：**

假设编码为 `New York = 0`、`California = 1`、`Florida = 2`，对于线性模型，State 特征的权重为标量 $w$，模型计算：

$$\hat{y} = w \cdot \text{State} + \text{其他项}$$

这意味着：
1. **虚假的顺序关系**：模型认为 California（1）比 New York（0）"大"，Florida（2）比 California（1）"大"。但这三个州之间并不存在任何有意义的自然顺序。

2. **虚假的距离关系**：模型认为 New York 和 California 之间的"距离"（1 - 0 = 1）等于 California 和 Florida 之间的距离（2 - 1 = 1），也等于 New York 和 Florida 距离的一半（2 - 0 = 2）。但现实中这三个州对预测目标的影响完全独立，没有这种倍数关系。

3. **参数不对称**：整数编码只需 1 个权重参数 $w$，但三个州可能对目标有完全不同的、独立的影响，无法用一个标量乘法来表达这种差异。

**独热编码为何正确：**

独热编码给每个类别分配独立的参数：

$$\hat{y} = w_{\text{NY}} \cdot \mathbb{1}[\text{NY}] + w_{\text{CA}} \cdot \mathbb{1}[\text{CA}] + w_{\text{FL}} \cdot \mathbb{1}[\text{FL}] + \text{其他项}$$

三个独立参数 $w_{\text{NY}}, w_{\text{CA}}, w_{\text{FL}}$ 可以分别学习每个州对预测目标的独立影响，不施加任何虚假的顺序或距离假设。

**结论：** 对名义类别特征（nominal categorical features，类别之间无自然顺序）使用整数编码会误导线性模型，使其学习到错误的数值关系。独热编码通过给每个类别独立的"开关"来避免这一问题。
