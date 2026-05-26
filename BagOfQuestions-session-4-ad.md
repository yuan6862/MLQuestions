## Question: Categorical Cross-Entropy Formula

For a multi-class classification problem with $n$ samples and $K$ classes, let $Y_{i,k}$ be the one-hot label and $\hat{Y}_{i,k}$ be the predicted probability.

1. Write the categorical cross-entropy loss over the full batch.
2. For one sample, if the true class is class 3, simplify the cross-entropy loss. Explain why a confident correct prediction has small loss.
3. Explain why a confident wrong prediction has large loss. Draw the curve of $-\log(p)$ as $p$ goes from 0 to 1.
4. On your drawing, mark where the model is confident and correct. On your drawing, mark where the model is confident and wrong.

---

## 中文翻译

**问题：多类别交叉熵公式**

对于一个有 $n$ 个样本、$K$ 个类别的多分类问题，设 $Y_{i,k}$ 为独热标签，$\hat{Y}_{i,k}$ 为预测概率。

1. 写出整个批次的分类交叉熵损失公式。
2. 对于单个样本，若真实类别为第 3 类，化简交叉熵损失。解释为什么自信地预测正确时损失较小。
3. 解释为什么自信地预测错误时损失较大。画出 $-\log(p)$ 关于 $p$（从 0 到 1）的曲线。
4. 在你的图上，标出模型自信且正确的位置。在你的图上，标出模型自信且错误的位置。

---

## 标准解答

### 第1题

**批次分类交叉熵损失公式：**

$$
\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \sum_{k=1}^{K} Y_{i,k} \log\left(\hat{Y}_{i,k}\right)
$$

其中：
- $n$ 为批次中的样本数量
- $K$ 为类别总数（MNIST 中 $K=10$）
- $Y_{i,k} \in \{0, 1\}$ 为样本 $i$ 属于类别 $k$ 的独热标签（one-hot label）
- $\hat{Y}_{i,k} \in (0,1)$ 为模型预测样本 $i$ 属于类别 $k$ 的概率
- 由于 $Y_{i,k}$ 是独热编码，每个样本只有一个 $k$ 满足 $Y_{i,k}=1$，其余均为 0

---

### 第2题

**单样本（真实类别为第 3 类）的化简：**

对于独热标签，$Y_{i,k} = 1$ 当且仅当 $k=3$，其余均为 0。因此求和中只有 $k=3$ 的项非零：

$$
\ell_i = -\sum_{k=1}^{K} Y_{i,k} \log\hat{Y}_{i,k} = -\log\hat{Y}_{i,3}
$$

即**损失等于真实类别预测概率的负对数**。

**为什么自信且正确时损失小：**

当模型对正确类别（第 3 类）给出高概率，例如 $\hat{Y}_{i,3} = 0.99$ 时：

$$
\ell_i = -\log(0.99) \approx 0.01 \quad \text{（损失极小）}
$$

$-\log(p)$ 在 $p \to 1$ 时趋近于 0，所以预测概率越接近 1，损失越小。

---

### 第3题

**为什么自信且错误时损失大：**

当模型对错误类别给出高概率（即真实类别的预测概率很低），例如 $\hat{Y}_{i,3} = 0.01$ 时：

$$
\ell_i = -\log(0.01) \approx 4.61 \quad \text{（损失极大）}
$$

$-\log(p)$ 在 $p \to 0$ 时趋近于 $+\infty$，所以模型对正确类别的预测概率越低（即越自信地预测错误），损失越大，惩罚越重。

**$-\log(p)$ 曲线示意图：**

```
-log(p)
  ^
  |
5 |*
  | *
4 |  *
  |   *
3 |    *
  |      *
2 |        *
  |           *
1 |               *
  |                    *
0 |____________________________*____
  0   0.1  0.2  0.4  0.6  0.8  1.0  p

  ← 自信且错误（p→0）    自信且正确（p→1）→
```

**曲线特性：**
- 当 $p = 1$：$-\log(1) = 0$（完全正确，无损失）
- 当 $p = 0.5$：$-\log(0.5) \approx 0.693$（不确定）
- 当 $p \to 0^+$：$-\log(p) \to +\infty$（完全错误，损失无穷大）
- 曲线是严格递减的凸函数，对错误预测的惩罚随置信度指数级增长

---

### 第4题

**在图上标记两种情形：**

```
-log(p)
  ^
  |
  |   ★ 自信且错误
5 |★  （模型给真实类别 p≈0.01，
  | *    loss ≈ 4.61，极大惩罚）
4 |  *
  |   *
3 |    *
  |      *
2 |        *
  |           *
1 |               *
  |                    *          ☆ 自信且正确
0 |____________________________*___☆
  0   0.1  0.2  0.4  0.6  0.8  1.0  p
                                    （模型给真实类别 p≈0.99，
                                      loss ≈ 0.01，极小惩罚）
```

- **★ 自信且错误**：位于曲线左端（$p \approx 0$），损失极大。例如模型以 99% 置信度预测成了错误类别，真实类别只被分配到 1% 的概率。
- **☆ 自信且正确**：位于曲线右端（$p \approx 1$），损失接近于 0。例如模型以 99% 置信度正确预测了真实类别。
