## Question: L1 vs L2 Regularization

In linear regression, we can add regularization terms to the loss function to prevent overfitting. Consider a 2D weight vector $W = [w_1, w_2]^T$ and a regularization parameter $\lambda > 0$. For simplicity, we ignore the scalar bias term $b$.

1. Write the L1 regularization penalty term and the L2 regularization penalty term for the weight vector $w$.

2. Draw two separate 2D coordinate systems with axes $w_1$ and $w_2$:
   - In the first plot, draw the region where the L1 penalty is less than or equal to a constant $t$ (i.e., $|w_1| + |w_2| \leq t$).
   - In the second plot, draw the region where the L2 penalty is less than or equal to a constant $t$ (i.e., $w_1^2 + w_2^2 \leq t^2$).
   - Overlay a set of elliptical loss contours. Mark the first point of contact where the expanding loss ellipse touches the regularized constraint region, 

3. Based on your drawings,  explain why L1 regularization tends to produce exactly zero weights (sparse solutions) while L2 regularization tends to only shrink weights toward zero without making them exactly zero.

4. While easily visualized in linear models, $L_1$ and $L_2$ regularization are heavily utilized in deep neural networks (where $L_2$ is often implemented as weight decay). Analyze the optimization behavior across these architectures at the boundaries of the hyperparameter space:
   * In a general sense, what happens to the network training and weight updates when $\lambda = 0$?
   * In a general sense, what happens to the learned weight parameters when $\lambda$ is set to an extremely large value ($\lambda \to \infty$)?

5. Explain why in deep learning L1 and L2 regularizations can improve validation performance even if it increases training loss.

---

## 中文翻译

**问题：L1 vs L2 正则化**

在线性回归中，我们可以向损失函数添加正则化项来防止过拟合。考虑一个二维权重向量 $W = [w_1, w_2]^T$ 和正则化参数 $\lambda > 0$。为简单起见，忽略标量偏置项 $b$。

1. 写出权重向量 $w$ 的 L1 正则化惩罚项和 L2 正则化惩罚项。

2. 画两个独立的二维坐标系（坐标轴为 $w_1$ 和 $w_2$）：
   - 在第一幅图中，画出 L1 惩罚值小于等于常数 $t$ 的区域（即 $|w_1| + |w_2| \leq t$）。
   - 在第二幅图中，画出 L2 惩罚值小于等于常数 $t$ 的区域（即 $w_1^2 + w_2^2 \leq t^2$）。
   - 叠加一组椭圆形损失等高线。标出扩展的损失椭圆首次接触约束区域的点。

3. 基于你的图形，解释为什么 L1 正则化倾向于产生恰好为零的权重（稀疏解），而 L2 正则化仅倾向于将权重缩小到接近零而不使其恰好为零。

4. 尽管在线性模型中容易可视化，L1 和 L2 正则化在深度神经网络中被广泛使用（L2 通常被实现为权重衰减）。分析这些架构在超参数空间边界处的优化行为：
   - 一般来说，当 $\lambda = 0$ 时，网络训练和权重更新会发生什么？
   - 一般来说，当 $\lambda$ 被设置为极大值（$\lambda \to \infty$）时，学到的权重参数会发生什么？

5. 解释为什么在深度学习中，即使 L1 和 L2 正则化增加了训练损失，它们仍然可以改善验证性能。

---

## 标准解答

### 第1题：L1 和 L2 正则化惩罚项

**L1 正则化惩罚项（Lasso，Least Absolute Shrinkage and Selection Operator）：**

$$\text{L1 Penalty} = \lambda \sum_j |W_j| = \lambda (|w_1| + |w_2|)$$

（对权重向量各分量取绝对值后求和，再乘以正则化强度 $\lambda$）

**L2 正则化惩罚项（Ridge，岭回归）：**

$$\text{L2 Penalty} = \lambda \sum_j W_j^2 = \lambda (w_1^2 + w_2^2)$$

（对权重向量各分量取平方后求和，再乘以 $\lambda$；有些实现中使用 $\frac{\lambda}{2}\sum W_j^2$ 以简化梯度计算）

**完整目标函数：**
- L1：$\mathcal{L}_{total} = \mathcal{L}_{train}(W) + \lambda(|w_1| + |w_2|)$
- L2：$\mathcal{L}_{total} = \mathcal{L}_{train}(W) + \lambda(w_1^2 + w_2^2)$

### 第2题：L1 和 L2 约束区域及损失等高线图示

**图一：L1 约束区域（菱形）**

```
    w_2
     |
   t |      ·
     |    ·   ·
     |  ·       ·         ← 椭圆形损失等高线（从右上方扩展）
   0 +────────────────> w_1
     |  ·       ·
     |    ·   ·           ◆ L1 约束区域（菱形/正方形旋转45°）
  -t |      ·             边界：|w_1| + |w_2| = t
     |
     菱形顶点坐标：(t,0), (-t,0), (0,t), (0,-t)

  首次接触点（★）通常在菱形的角点处，如 (t, 0) 或 (0, t)
  —— 即其中一个权重为零的位置
```

**图二：L2 约束区域（圆形）**

```
    w_2
     |
   t |    · · ·
     |  ·       ·         ← 椭圆形损失等高线
     | ·         ·
   0 +────────────────> w_1
     | ·         ·
     |  ·       ·         ○ L2 约束区域（圆形）
  -t |    · · ·           边界：w_1² + w_2² = t²
     |
  首次接触点（★）通常在圆的侧面，不在坐标轴上
  —— 即两个权重通常都非零
```

**关键差异：** L1 约束区域（菱形）有尖锐的角点，正好位于坐标轴上（某个权重 = 0）。L2 约束区域（圆形）表面光滑，没有角点。

### 第3题：L1 产生稀疏解、L2 不产生稀疏解的几何原因

**从几何角度解释：**

优化过程等价于：找到最小的损失等高线，使其与约束区域相交。随着损失等高线从最优点向外扩展，它会在某处"首次接触"约束区域。

**L1（菱形约束）产生稀疏解的原因：**

菱形的角点（如 $(t, 0)$ 或 $(0, t)$）是沿坐标轴方向最"突出"的部分。损失函数的椭圆形等高线大概率首先"碰到"菱形的角点，而这些角点恰好对应至少一个权重为零的情况（稀疏解）。即便椭圆的中心（不加正则化的最优点）不在坐标轴上，由于菱形的几何形状，接触点仍然倾向于落在角点（稀疏）而非边上（非稀疏）。

**L2（圆形约束）不产生稀疏解的原因：**

圆形约束区域没有角点，表面处处光滑。损失椭圆与圆的首次接触点通常位于圆的侧面某处，两个权重 $w_1$ 和 $w_2$ 都非零（只是被压缩变小了）。L2 正则化将权重向原点方向"拉拢"（shrinkage），但只有当椭圆中心恰好在坐标轴上时，接触点才会落在轴上（即只有在极特殊情况下才会产生零权重）。

**从梯度角度补充解释：**

- L1 的梯度：$\partial(\lambda|w_j|)/\partial w_j = \lambda \cdot \text{sign}(w_j)$（常数大小），当权重接近零时，梯度不减小，可以"一路推到零"；
- L2 的梯度：$\partial(\lambda w_j^2)/\partial w_j = 2\lambda w_j$（正比于权重大小），当权重越来越小时，梯度也越来越小，趋向零但无法真正到达零（在没有精确有限步骤的情况下）。

### 第4题：$\lambda = 0$ 和 $\lambda \to \infty$ 时的优化行为

**当 $\lambda = 0$ 时（无正则化）：**

正则化项消失，目标函数退化为纯训练损失：
$$\mathcal{L}_{total} = \mathcal{L}_{train}(W) + 0 = \mathcal{L}_{train}(W)$$

- 优化器完全以最小化训练损失为目标，没有任何约束来限制权重的大小；
- 权重可以自由增长到任意大小，模型有完全的"自由度"去拟合训练数据的细节（包括噪声）；
- 对于表达能力强的深度神经网络，这往往导致**严重的过拟合**：训练损失极低，但验证损失较高；
- 模型复杂度不受控制，泛化能力可能较差。

**当 $\lambda \to \infty$ 时（极强正则化）：**

正则化项主导目标函数，惩罚项相对于训练损失变得无限大：
$$\mathcal{L}_{total} \approx \lambda \sum_j W_j^2 \quad (\lambda \to \infty)$$

- 为了使总损失最小，优化器必须使权重惩罚趋向零；
- 所有学习到的权重参数 $W_j$ 趋近于零（对 L1 和 L2 均成立）；
- **L2 极限**：所有权重 → 0，网络的每个神经元输出接近于零（偏置项若不被正则化则保留），网络相当于输出一个常数（如均值预测器），完全**欠拟合**；
- **L1 极限**：权重被压缩为精确的零，网络实际上失去了所有参数，完全欠拟合；
- 总结：$\lambda \to \infty$ 时，模型从过拟合端跳到欠拟合端，在训练集和验证集上都表现很差。

这说明 $\lambda$ 需要通过超参数搜索（如交叉验证）在 $[0, \infty)$ 范围内寻找最优值。

### 第5题：正则化增加训练损失却改善验证性能的原因

**核心原因：正则化降低了模型的有效复杂度，减少了过拟合**

在深度学习中，未加正则化的模型往往具有远超问题需要的参数量（过参数化）。没有正则化时，模型会"利用"这些额外的自由度去记忆训练数据的噪声和特有模式，导致：
- 训练损失极低（甚至接近 0）；
- 但验证损失较高（因为记住的噪声不能泛化）。

**加入正则化后发生了什么：**

1. **训练损失略微上升**：正则化项强迫优化器接受一个在训练数据上拟合"稍差"的解，惩罚那些让权重过大的参数组合，模型不再能对每个训练样本完美拟合。

2. **验证损失显著下降**：
   - 正则化阻止了权重变得过大，相当于限制了模型的"记忆能力"；
   - 模型被迫学习更简单、更平滑的函数，这些函数更好地描述了数据的真实规律（而非噪声）；
   - 学到的规律具有更好的泛化性：它能在未见数据上同样适用，而不仅仅适用于训练集。

3. **偏差-方差权衡的体现**：
   - 正则化引入了少量偏差（模型受到约束，训练误差上升）；
   - 换来了方差的大幅降低（模型不再对训练数据的偶然特征过度敏感）；
   - 在过拟合区域，方差减少带来的验证性能提升 >> 偏差增加带来的训练性能损失，总体效果是正向的。

**类比：** 正则化就像考试中规定不能死记硬背答案，必须用通用方法解题。表面上看答题速度慢了（训练损失上升），但真正理解了方法后，遇到新题也能做对（验证性能提升）。
