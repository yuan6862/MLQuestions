## Question: Full-Batch Gradient Descent versus Mini-Batch SGD

For a dataset $\mathcal{D}=\{(x^{(i)},y^{(i)})\}_{i=1}^n$, full-batch gradient descent computes a gradient using all $n$ training examples. Mini-batch SGD computes a gradient using a mini-batch $\mathcal{B}$ of size $B$, where $1 < B \ll n$ in the practical mini-batch meaning of SGD.

Full-batch gradient:

$$
g = \frac{1}{n}\sum_{i=1}^{n}\frac{\partial \ell^{(i)}}{\partial W}.
$$

Mini-batch gradient:

$$
g = \frac{1}{B}\sum_{i\in\mathcal{B}}\frac{\partial \ell^{(i)}}{\partial W}.
$$

1. Explain the meaning of $B$ and $\mathcal{B}$. What is the batch size for full-batch gradient descent?
2. Draw two optimization paths: a smooth full-batch path and a noisier mini-batch path. Why can full-batch gradient descent be expensive for very large datasets?
3. Why can mini-batch SGD be faster in practice? Why can mini-batch noise sometimes help optimization?

---

## 中文翻译

**问题：全批量梯度下降 vs 小批量随机梯度下降**

对于数据集 $\mathcal{D}=\{(x^{(i)},y^{(i)})\}_{i=1}^n$，全批量梯度下降使用全部 $n$ 个训练样本计算梯度。小批量 SGD 使用大小为 $B$ 的小批量 $\mathcal{B}$ 计算梯度，其中 $1 < B \ll n$（这是 SGD 的实用小批量含义）。

全批量梯度：

$$
g = \frac{1}{n}\sum_{i=1}^{n}\frac{\partial \ell^{(i)}}{\partial W}.
$$

小批量梯度：

$$
g = \frac{1}{B}\sum_{i\in\mathcal{B}}\frac{\partial \ell^{(i)}}{\partial W}.
$$

1. 解释 $B$ 和 $\mathcal{B}$ 的含义。全批量梯度下降的批大小是多少？
2. 画两条优化路径：一条平滑的全批量路径和一条噪声更大的小批量路径。为什么全批量梯度下降对非常大的数据集可能代价高昂？
3. 为什么小批量 SGD 在实践中可以更快？为什么小批量的噪声有时有助于优化？

---

## 标准解答

### 第1题：$B$、$\mathcal{B}$ 的含义及全批量的批大小

- **$B$（批大小，batch size）**：每次参数更新时从训练集中随机抽取的样本数量，是一个标量正整数。例如 $B=64$ 表示每次更新使用 64 个样本。

- **$\mathcal{B}$（小批量集合，mini-batch set）**：当前这次更新所使用的具体样本的下标集合（或样本集合），$|\mathcal{B}| = B$。例如 $\mathcal{B} = \{3, 17, 42, \ldots\}$，共 $B$ 个样本编号。

- **全批量梯度下降的批大小**：$B = n$，即使用数据集中的全部 $n$ 个样本计算一次梯度。对应的集合 $\mathcal{B} = \{1, 2, \ldots, n\}$。

### 第2题：优化路径对比图及全批量代价高的原因

**优化路径示意（二维参数空间 $w_1$-$w_2$）：**

```
w_2
 |
 |   * ← 起始点
 |    \
 |     \  全批量路径（平滑）
 |      \
 |       \
 |        \
 |         ★ ← 最优点
 |
 |   * ← 起始点
 |    ~\
 |   ~  ~\   小批量路径（噪声，锯齿状）
 |  ~     ~~\
 |          ~~\
 |             ~~~★ ← 最优点附近
 +------------------------> w_1

  全批量：平滑的直线趋势
  小批量：锯齿抖动，但整体趋向最小值
```

**全批量梯度下降对大数据集代价高昂的原因：**

每次参数更新都必须遍历全部 $n$ 个训练样本，计算每个样本的损失和偏导数，然后平均。当 $n$ 极大时（如 ImageNet 有 128 万张图片），单次梯度计算就需要处理所有数据，导致：
1. **时间代价极高**：每次更新所需时间与 $n$ 成正比；
2. **内存压力大**：需要同时处理大量样本的中间激活值；
3. **每个 epoch 只更新一次**：参数修正频率极低，模型收敛缓慢。

对于大型数据集，通常需要等待数小时甚至数天才能完成一次参数更新，实用性极差。

### 第3题：小批量 SGD 更快的原因，以及噪声有助于优化的原因

**小批量 SGD 在实践中更快的原因：**

1. **更新频率高**：每个 epoch 执行 $n/B$ 次参数更新（而非全批量的 1 次），在相同训练时间内参数可以经历更多次修正，模型更快向最优解逼近。

2. **GPU 并行效率**：批大小 $B$（如 64~256）能高效利用 GPU 的矩阵并行运算，相比 $B=1$ 的纯在线学习大幅提升硬件利用率，同时又避免全批量的内存瓶颈。

3. **早期收敛快**：在训练初期，模型参数距离最优解很远，此时用少量样本估计的梯度方向通常已足够正确，不必每次都用全部数据才能做出有效更新。

**小批量噪声有时有助于优化的原因：**

1. **逃脱尖锐局部最小值（sharp local minima）**：损失曲面存在很多尖锐的局部最小值和鞍点。小批量的随机梯度估计具有噪声，这种噪声相当于一种随机扰动，有机会"弹出"尖锐局部最小值，继续探索参数空间，最终找到更平坦（flat）的最小值，而平坦最小值通常对应更好的泛化性能。

2. **隐式正则化效果**：梯度噪声使得参数更新不过度依赖某些特定样本，具有一定的正则化效果，有助于减少过拟合。

3. **逃脱鞍点**：高维损失曲面中鞍点（saddle point）普遍存在，全批量梯度在鞍点处可能接近零导致停滞，而噪声梯度可以使参数沿某一方向继续移动，加速逃脱鞍点。
