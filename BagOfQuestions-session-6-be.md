## Question: L1 and L2 Regularization — Formula, Geometry, and Intuition

In linear regression, regularization helps prevent overfitting by adding penalty terms to the loss function. Let $\mathcal{L}_{train}(W)$ be the original data loss and $\lambda > 0$ be the regularization strength.

1. Write the complete objective function for linear regression with L1 regularization (Lasso).
2. Write the complete objective function for linear regression with L2 regularization (Ridge).
3. Which regularization method (L1 or L2) can produce exactly zero weights? Which one tends to shrink weights smoothly?
4. In 2D space with weights $w_1$ and $w_2$, draw two figures:
   - First figure: Show data loss contours (ellipses) and the L1 constraint region. Mark where a contour first touches the constraint region.
   - Second figure: Show data loss contours (ellipses) and the L2 constraint region. Mark where a contour first touches the constraint region.
5. Based on your drawings, explain why one method leads to sparse solutions (feature selection) while the other does not.
6. Why is $\lambda$ considered a hyperparameter that needs tuning?

---

## 中文翻译

**问题：L1 和 L2 正则化——公式、几何与直觉**

在线性回归中，正则化通过向损失函数添加惩罚项来帮助防止过拟合。设 $\mathcal{L}_{train}(W)$ 为原始数据损失，$\lambda > 0$ 为正则化强度。

1. 写出带 L1 正则化（Lasso）的线性回归完整目标函数。
2. 写出带 L2 正则化（Ridge）的线性回归完整目标函数。
3. 哪种正则化方法（L1 或 L2）能产生恰好为零的权重？哪种倾向于平滑地缩小权重？
4. 在权重为 $w_1$ 和 $w_2$ 的二维空间中，画两幅图：
   - 第一幅图：展示数据损失等高线（椭圆）和 L1 约束区域。标出等高线首次接触约束区域的点。
   - 第二幅图：展示数据损失等高线（椭圆）和 L2 约束区域。标出等高线首次接触约束区域的点。
5. 根据你的图形，解释为什么一种方法导致稀疏解（特征选择），而另一种方法不会。
6. 为什么 $\lambda$ 被认为是需要调整的超参数？

---

## 标准解答

### 第1题：带 L1 正则化（Lasso）的完整目标函数

$$\boxed{\mathcal{L}_{total}(W) = \mathcal{L}_{train}(W) + \lambda \sum_j |W_j|}$$

展开形式（二维权重向量 $W = [w_1, w_2]^T$）：

$$\mathcal{L}_{total}(W) = \mathcal{L}_{train}(w_1, w_2) + \lambda (|w_1| + |w_2|)$$

- **Lasso** 是 Least Absolute Shrinkage and Selection Operator 的缩写；
- L1 惩罚项 $\lambda \sum_j |W_j|$ 对每个权重的绝对值进行惩罚；
- L1 正则化的一个显著特性是能产生**稀疏解**（部分权重精确为零），起到特征选择的作用。

### 第2题：带 L2 正则化（Ridge）的完整目标函数

$$\boxed{\mathcal{L}_{total}(W) = \mathcal{L}_{train}(W) + \lambda \sum_j W_j^2}$$

展开形式：

$$\mathcal{L}_{total}(W) = \mathcal{L}_{train}(w_1, w_2) + \lambda (w_1^2 + w_2^2)$$

（另一种常见写法使用 $\frac{\lambda}{2}\sum_j W_j^2$，以使梯度计算结果中的 $2\lambda$ 因子消掉，得到干净的 $\lambda W_j$，但两种形式等价。）

- **Ridge**（岭回归）对每个权重的平方进行惩罚；
- L2 正则化倾向于将权重均匀压缩到接近零（但通常不到精确为零）；
- 在深度学习中，L2 正则化等价于**权重衰减（Weight Decay）**，因为梯度更新时额外减去 $2\lambda\eta W_j$，相当于每步乘以一个小于 1 的衰减因子。

### 第3题：哪种方法产生精确零权重，哪种平滑缩小权重

**L1 正则化（Lasso）** 能产生**恰好为零的权重**（稀疏解）。

原因：L1 惩罚项 $\lambda|W_j|$ 的梯度是 $\lambda \cdot \text{sign}(W_j)$（常数绝对值），不随权重大小变化。当优化过程将权重推向零时，梯度不减小，可以一步步将权重推到精确的零值，因此某些权重会被完全"剔除"（置零）。这相当于自动进行**特征选择**：权重为零的特征被忽略。

**L2 正则化（Ridge）** 倾向于**平滑地将权重缩小至接近零，而非精确为零**。

原因：L2 惩罚项 $\lambda W_j^2$ 的梯度是 $2\lambda W_j$（正比于权重大小）。当权重越来越小时，梯度也越来越小，推动力减弱，权重在实践中趋向极小的正负值，而非精确的零。L2 将所有权重按比例均匀缩小，没有选择性地将某些权重置零。

### 第4题：L1 和 L2 约束区域与损失等高线的几何图示

**第一幅图：L1 约束（菱形）与损失等高线**

```
    w_2
     |
   t |         ◆ ← 菱形顶点 (0,t)
     |       /   \
     |     /       \          ○ ○ ○        ← 损失等高线（椭圆，从右上方同心圆
     |   /     ★     \     ○       ○          向左扩展，中心在右上方）
     |  ◆（-t,0）  （t,0）◆   ← ★ = 首次接触点（菱形角点）
     |   \           /     ○       ○
     |     \       /          ○ ○ ○
     |       \   /
  -t |         ◆ ← 菱形顶点 (0,-t)
     |
     +────────────────────────────────> w_1

  L1 约束区域：菱形 |w_1| + |w_2| ≤ t
  首次接触点 ★：损失等高线首先碰到菱形的角点（如 (t, 0)，此处 w_2 = 0）
  → 产生稀疏解（w_2 = 0，该特征被剔除）
```

**第二幅图：L2 约束（圆形）与损失等高线**

```
    w_2
     |
   t |         ╭─────╮
     |       ╭           ╮         ○ ○ ○        ← 损失等高线（椭圆）
     |      ╭       ★       ╮   ○       ○
     |      │               │ ○           ○
     |      ╭               ╮   ○       ○
     |       ╰           ╯         ○ ○ ○
  -t |         ╰─────╯
     |
     +────────────────────────────────> w_1

  L2 约束区域：圆形 w_1² + w_2² ≤ t²
  首次接触点 ★：损失等高线首先碰到圆的侧面某处（不在坐标轴上）
  → 两个权重都非零（非稀疏解）
```

### 第5题：为何 L1 产生稀疏解而 L2 不产生

**几何原因：**

L1 约束区域（菱形）有**尖锐的角点**，这些角点恰好位于坐标轴上，对应某个权重为零的情况。

当优化问题等价于"找最小的损失等高线（椭圆），使其恰好接触约束区域"时：
- 椭圆从外向内收缩，会**首先碰到菱形的角点**（因为角点在坐标轴上是"突出来的"，最容易被扩展的椭圆碰到）；
- 角点处 $w_2 = 0$（或 $w_1 = 0$），产生稀疏解；
- 即便椭圆的中心（无正则化最优解）不在坐标轴上，由于菱形几何的作用，接触点仍会落在角点处。

L2 约束区域（圆形）**表面光滑，没有角点**：
- 从任何方向接触圆，首先碰到的是圆的侧面（弧面），不会恰好落在坐标轴上；
- 接触点处两个权重通常都非零，只是被等比例缩小了；
- 仅在极特殊情况下（椭圆中心恰在某坐标轴上），才可能有一个权重为零。

**梯度角度的补充原因：**

- L1 梯度：$\partial|w_j|/\partial w_j = \text{sign}(w_j)$（在 $w_j \neq 0$ 处），大小恒定不随 $|w_j|$ 减小；
- L2 梯度：$\partial w_j^2/\partial w_j = 2w_j$，随 $|w_j|$ 减小而趋向零；
- L1 能"强行推到零"，L2 只能"越推越慢，永远趋近但不到达零"。

### 第6题：$\lambda$ 为何需要作为超参数进行调整

**$\lambda$ 是正则化强度的控制旋钮，不同任务和数据需要不同的值：**

**原因一：$\lambda$ 的影响是连续的，且与数据相关**

| $\lambda$ 值 | 效果 | 问题 |
|-------------|------|------|
| $\lambda = 0$ | 无正则化 | 可能过拟合 |
| $\lambda$ 太小 | 正则化不足 | 仍可能过拟合 |
| $\lambda$ 适中 | 平衡偏差-方差 | 最优性能 |
| $\lambda$ 太大 | 正则化过强 | 欠拟合（权重全近零）|
| $\lambda \to \infty$ | 权重全为零 | 模型无意义 |

最优的 $\lambda$ 取决于：数据集大小（数据越多，过拟合风险越小，$\lambda$ 可以越小）、模型复杂度、任务中信号与噪声的比例等因素。这些都是先验未知的，无法在训练前确定。

**原因二：$\lambda$ 无法通过梯度下降自动学习**

模型参数（$W$）通过最小化训练损失来学习，但 $\lambda$ 控制的是训练损失的定义本身。如果将 $\lambda$ 也作为训练的一部分来优化，梯度下降会倾向于将 $\lambda$ 推向 0（消除正则化），因为这样训练损失最小——这完全违背了正则化的初衷。

**原因三：$\lambda$ 必须通过验证集上的泛化性能来选择**

正确的 $\lambda$ 选择方法是：
1. 候选一组 $\lambda$ 值（如 $10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10, \ldots$）；
2. 对每个 $\lambda$，用训练集训练模型；
3. 在验证集（或通过 k 折交叉验证）上评估验证损失；
4. 选择验证损失最低的 $\lambda$；
5. 最后在测试集上报告该模型的泛化性能。

这个选择过程发生在"训练之外"，因此 $\lambda$ 属于**超参数**（hyperparameter），需要人工或自动化（如网格搜索、随机搜索、贝叶斯优化）进行调整。
