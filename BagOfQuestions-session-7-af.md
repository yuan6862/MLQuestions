## Question: Hyperparameter Configurations and Failure Modes

Improperly configured hyperparameters can cause distinct training or generalization failures, leading to problems such as divergence, severe overfitting, or underfitting.

Describe the typical impact on both training performance and validation performance for each of the following scenarios:

1. The learning rate $\eta$ is set to an excessively large value.
2. The learning rate $\eta$ is set to an excessively small, non-zero value.
3. The dropout drop probability $p$ is set too close to 1.
4. The L2 regularization penalty strength $\lambda$ is set too close to 0.
5. The neural network depth and capacity are exceptionally large relative to a very small training dataset.
6. The mini-batch size used for stochastic optimization is set to an extremely small value (e.g., a batch size of 1).

---

## 中文翻译

### 问题：超参数配置与失败模式

不正确的超参数配置会导致明显的训练或泛化失败，引发梯度爆炸（发散）、严重过拟合或欠拟合等问题。

请针对以下每种情况，描述其对训练性能和验证性能的典型影响：

1. 学习率 $\eta$ 设置得过大。
2. 学习率 $\eta$ 设置得过小（但不为零）。
3. Dropout 丢弃概率 $p$ 设置得过于接近 1。
4. L2 正则化惩罚强度 $\lambda$ 设置得过于接近 0。
5. 神经网络的深度和容量相对于非常小的训练数据集而言过大。
6. 随机优化使用的 mini-batch 大小设置得极小（例如 batch size = 1）。

---

## 标准解答

**情况1：学习率 $\eta$ 设置得过大**

- **训练性能：** 训练损失**不下降甚至震荡/发散**。参数更新步幅过大，每次更新都"跳过"了损失曲面的最优点，导致梯度下降在谷底来回弹跳。极端情况下，损失可能趋向无穷大（梯度爆炸/数值溢出），训练完全失败（NaN损失）。
- **验证性能：** 与训练性能同步恶化，验证损失也会震荡或发散。由于训练本身就失败了，不存在有意义的泛化能力。
- **直觉：** 就像试图用巨大的步子走进一个狭窄的山谷，每次都会跨过谷底冲到另一边的山坡上。

**情况2：学习率 $\eta$ 设置得过小（但不为零）**

- **训练性能：** 训练损失**下降极其缓慢**，在给定的训练轮次内远未收敛到良好的局部最优解。训练曲线几乎是水平的。最终（如果训练时间足够长）可以收敛，但实际中训练时间会非常长。
- **验证性能：** 由于训练本身欠收敛，验证损失也会保持较高水平。这是一种**欠拟合**的表现——模型没有充分学习训练数据的规律。
- **直觉：** 就像用极小的步子走路，方向是对的，但速度太慢，在有限时间内走不到目的地。

**情况3：Dropout 丢弃概率 $p$ 设置得过于接近 1**

- **训练性能：** 训练损失很高，训练准确率很低。几乎所有神经元在每次前向传播时都被丢弃（例如 $p=0.99$ 时，平均只有 1% 的神经元存活），网络实际上几乎没有容量可用，无法学习任何有意义的表示。
- **验证性能：** 验证性能同样很差。这是严重的**欠拟合**——模型太弱，连训练数据都学不好，更无法泛化到验证集。
- **本质：** 过强的 Dropout 是过度正则化，将模型容量限制到了远低于任务所需的水平。

**情况4：L2 正则化惩罚强度 $\lambda$ 设置得过于接近 0**

- **训练性能：** 训练损失很低，训练准确率很高（甚至接近 100%）。由于正则化几乎为零，模型不受约束，可以自由地拟合训练数据，包括噪声。
- **验证性能：** 验证损失较高，验证准确率远低于训练准确率。这是典型的**过拟合**——模型记住了训练数据的细节，但泛化能力差。
- **直觉：** 没有惩罚项约束，权重可以任意增大，模型会利用大权重来精确拟合每个训练样本的噪声。

**情况5：神经网络深度和容量相对于小训练数据集过大**

- **训练性能：** 训练损失很低甚至接近于 0，训练准确率接近 100%。大容量模型拥有比训练样本数更多的参数，足以"记住"每个训练样本（甚至包括标签噪声）。
- **验证性能：** 验证性能显著低于训练性能，验证损失高，出现严重的**过拟合**。训练集和验证集之间的性能差距（泛化差距）极大。
- **根本原因：** 当参数数量远大于训练样本数量时，存在无数个能完美拟合训练数据的解，模型会找到其中一个"走捷径"的解（死记硬背），而不是学到真正的规律。

**情况6：Mini-batch 大小设置为极小值（如 batch size = 1）**

- **训练性能：** 训练损失**最终可能收敛**，但过程非常嘈杂（高方差）。每次梯度更新仅基于单个样本，梯度估计噪声极大，损失曲线会剧烈震荡。计算效率低（无法利用 GPU 并行计算）。
- **验证性能：** 有时最终的验证性能还可以接受（SGD 的随机性有一定正则化效果），但训练过程极不稳定。在实践中，由于梯度噪声过大，难以调参，且训练时间极长，通常不推荐使用。
- **补充：** 极小的 batch size（如 SGD, batch=1）引入的高随机性有时会帮助模型跳出局部极小值（有一定探索效果），但总体上稳定性和效率都不如适中的 batch size（如 32、64、128）。
