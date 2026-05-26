## Question: Two Spirals in TensorFlow Playground and Representation Learning

Consider binary classification in TensorFlow Playground with the **Spiral** dataset, raw inputs $(x_1, x_2)$, and sigmoid output probability $\hat y=\sigma(z)$.

1. **Stage 1 (Raw features, no hidden layer).** Use only $x_1, x_2$ and no hidden layers. Write the model score
   $$
   z = w_1x_1 + w_2x_2 + b,
   $$
   then explain why this boundary class cannot separate two intertwined spirals.
2. **Stage 2 (Manual feature engineering).** Add polynomial terms $x_1^2, x_2^2, x_1x_2$, and optionally sinusoidal terms $\sin(x_1), \sin(x_2)$. Write an explicit transformed feature map $\phi(x)$ and a linear-in-parameters score $z=w^T\phi(x)+b$. Explain the expected effect: partial improvement and richer curvature, but still limited global spiral separation.
3. **Stage 3 (Add depth).** Keep the same input features and add hidden layers with ReLu activations, for example one hidden layer (6--8 neurons), then two or three layers (about 8--12 neurons each). Explain how compositions
   $$
   x \rightarrow h^{(1)} \rightarrow h^{(2)} \rightarrow \cdots \rightarrow \hat y
   $$
   can be interpreted as progressively transforming coordinates so classes become easier to separate.
4. Draw and label a four-panel progression of decision boundaries for: (i) raw logistic model, (ii) engineered features only, (iii) shallow network, and (iv) deeper network. For each panel, add one sentence describing what geometric structure is captured and what remains incorrect.
5. Write a short concluding paragraph (3--5 sentences): Why is the two-spirals experiment a strong argument for deep learning, and why is "deep works because of learned representations" a stronger explanation than "deep works because it has many parameters"?

---

## 中文翻译

## 题目：TensorFlow Playground 中的双螺旋与表示学习

在 TensorFlow Playground 中考虑二分类，使用**螺旋（Spiral）**数据集，原始输入 $(x_1, x_2)$，sigmoid 输出概率 $\hat y=\sigma(z)$。

1. **阶段 1（原始特征，无隐藏层）。** 仅使用 $x_1, x_2$，无隐藏层。写出模型得分，然后解释为什么这类边界无法分开两个交织的螺旋线。
2. **阶段 2（手动特征工程）。** 添加多项式项 $x_1^2, x_2^2, x_1x_2$ 以及可选的正弦项 $\sin(x_1), \sin(x_2)$。写出显式变换特征映射 $\phi(x)$ 和参数线性的得分 $z=w^T\phi(x)+b$。解释预期效果：部分改善、更丰富的曲率，但全局螺旋分离仍然有限。
3. **阶段 3（增加深度）。** 保持相同输入特征，添加带 ReLU 激活的隐藏层，例如一个隐藏层（6-8 个神经元），然后两三层（每层约 8-12 个神经元）。解释组合 $x \rightarrow h^{(1)} \rightarrow h^{(2)} \rightarrow \cdots \rightarrow \hat y$ 如何被理解为逐步变换坐标，使类别更容易分离。
4. 画出并标注决策边界的四阶段进展：(i) 原始逻辑回归，(ii) 仅工程特征，(iii) 浅层网络，(iv) 更深的网络。对每个面板各写一句话描述捕获了什么几何结构、还有什么不正确。
5. 写一个简短的结论段落（3-5 句）：为什么双螺旋实验是深度学习的有力论据？为什么"深度有效是因为学到了表示"比"深度有效是因为有很多参数"是更强的解释？

---

## 标准解答

### 第1题：原始特征的局限性

**模型得分：**

$$z = w_1 x_1 + w_2 x_2 + b$$

**为什么无法分离双螺旋：**

两个交织的螺旋线是典型的**非线性不可分**问题。仅使用原始特征 $(x_1, x_2)$，决策边界只能是直线（$w_1 x_1 + w_2 x_2 + b = 0$）。

双螺旋的结构特点：两类数据沿相反方向旋转缠绕在一起，任何一条直线都必然会同时穿过两个类别的多个"段落"。无论直线的斜率或截距如何调整，都无法将螺旋 A 的全部点与螺旋 B 的全部点分开。这不是参数选择问题，而是**模型表达能力不足**——线性边界无法表达螺旋形结构所需的弯曲路径。

---

### 第2题：手动特征工程的效果

**变换特征映射（含多项式和正弦项）：**

$$\phi(x) = \begin{bmatrix} x_1 \\ x_2 \\ x_1^2 \\ x_2^2 \\ x_1 x_2 \\ \sin(x_1) \\ \sin(x_2) \end{bmatrix}$$

**参数线性的得分：**

$$z = w^T \phi(x) + b = w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_2^2 + w_5 x_1 x_2 + w_6 \sin(x_1) + w_7 \sin(x_2) + b$$

**预期效果分析：**

- **部分改善：** 多项式项允许决策边界成为圆锥曲线（圆、椭圆），正弦项引入了周期性曲率，能够捕捉螺旋的局部弯曲特征，相比纯线性有明显提升。
- **仍然有限：** 螺旋线是**全局性**的、有多个"圈"的非线性结构。固定的多项式基函数（即使加上正弦）仍然是**预先指定**的特征，无法自适应地学习螺旋的精确几何形状。正弦函数能捕捉一些周期性，但频率是固定的，无法匹配任意螺旋的旋转周期。边界依然会在螺旋缠绕最紧密的区域出错。

---

### 第3题：增加深度的表示学习解释

**逐层坐标变换的直觉：**

每个隐藏层对输入进行一次"坐标变换"（非线性映射）：

$$x \xrightarrow{W^{(1)}, \text{ReLU}} h^{(1)} \xrightarrow{W^{(2)}, \text{ReLU}} h^{(2)} \xrightarrow{\cdots} \hat{y}$$

**各层的作用：**

- **第 1 隐藏层 $h^{(1)}$：** 学习局部的线性分块（ReLU 将空间划分为折线形区域），将原始的螺旋坐标系扭曲成更易处理的形状。
- **第 2 隐藏层 $h^{(2)}$：** 在 $h^{(1)}$ 的基础上进一步组合，捕捉更复杂的全局结构（螺旋的多圈旋转模式）。
- **更深的层：** 每一层都在上一层的"展开"表示上继续提炼，最终使两类数据在高维表示空间中变得**线性可分**。

**关键洞察：** 深度网络的最后一层分类器（逻辑回归层）只需做线性分类，但这是在网络学到的"展开后的螺旋"表示上进行的，在原始空间中对应非常复杂的曲线边界。**深度创造了分层表示，让非线性问题变得线性可分。**

---

### 第4题：四阶段决策边界进展

**文字描述（配合想象性示意图）：**

```
(i) 原始逻辑回归           (ii) 工程特征               (iii) 浅层网络             (iv) 更深网络
┌──────────────┐          ┌──────────────┐           ┌──────────────┐         ┌──────────────┐
│  A  /  B     │          │  A ╭──╮ B   │           │ A ╭~╮ B      │         │A╭────────╮B  │
│ A  /  B  B  │          │ A ╭╯  ╰╮B  │           │A╭╯   ╰╮B    │         │╭╯ A  B  ╰╮   │
│A  /  B   B  │          │A ╯  AB ╰B  │           │╯  AB   ╰B   │         │╯ABBA  ABBA╰  │
│  /   A  B   │          │   ╭──────╮  │           │ ╭──────╮     │         │ ╭──────────╮  │
│ /  A   A    │          │  ╯  A A  ╰ │           │╯  A A  ╰    │         │╯  A A A A  ╰ │
└──────────────┘          └──────────────┘           └──────────────┘         └──────────────┘
```

**(i) 原始逻辑回归：**
仅捕捉到一个全局方向（直线将两类粗略分开），完全无法追踪螺旋曲线；两个螺旋臂在空间各处都被错误分类。

**(ii) 仅工程特征：**
边界变为曲线（圆形或波浪形），可以在某些区域正确分开螺旋，但在螺旋紧密缠绕区域仍有大量错误；边界不连续或不规则。

**(iii) 浅层网络（1 层，6-8 神经元）：**
边界出现了多个弯曲和折叠，能够追踪螺旋的一些"圈"，整体准确率明显提升，但在螺旋末端或中心区域仍可能有误分类。

**(iv) 更深网络（2-3 层，每层 8-12 神经元）：**
边界非常复杂，紧密地沿两个螺旋臂的轮廓延伸，几乎完全正确地分离了两个类别；这只有通过多层组合表示才能实现。

---

### 第5题：结论段落

双螺旋实验是深度学习最经典的论据之一，因为它清楚地展示了一个不能用任何固定手工特征轻易解决的问题——螺旋数据在原始坐标下无论如何都无法被线性或低次多项式边界分开，而深度网络能够从数据中自动学习到将螺旋"展开"的坐标变换，使两类在表示空间中变得线性可分。"深度有效是因为学到了表示"比"深度有效是因为有很多参数"更强，是因为宽度极大的浅层网络（参数更多）在螺旋问题上依然无法达到深层网络的效果——参数数量本身不是关键，而是**层次化的特征提取和坐标变换能力**。每一层学到的表示都是对上一层的非线性组合，形成从局部到全局、从低级到高级的特征层次结构，这种结构化的归纳偏置（inductive bias）才是深度网络真正的优势所在，而不是简单地靠更多参数"记住"训练数据。
