## Question: Why Sigmoid Plus Binary Cross-Entropy Simplifies

For a sigmoid neuron,

$$
\hat y = \sigma(z)=\frac{1}{1+e^{-z}}.
$$

The binary cross-entropy loss for one example is

$$
\ell = -\left[y\log(\hat y)+(1-y)\log(1-\hat y)\right].
$$

1. Compute $\frac{\partial \ell}{\partial \hat y}$.
2. Compute $\frac{\partial \hat y}{\partial z}$. Multiply the two derivatives and simplify.
3. Show the final result $\frac{\partial \ell}{\partial z}=\hat y-y$. Explain why this simplification is useful for implementation.
4. Explain what happens to $\hat y-y$ when the prediction is too high for an example with $y=0$. Explain what happens to $\hat y-y$ when the prediction is too low for an example with $y=1$.

---

## 中文翻译

**问题：为什么 Sigmoid 加二元交叉熵会简化**

对于一个 sigmoid 神经元，$\hat{y} = \sigma(z)=\frac{1}{1+e^{-z}}$，单个样本的二元交叉熵损失为 $\ell = -[y\log(\hat{y})+(1-y)\log(1-\hat{y})]$。

1. 计算 $\frac{\partial \ell}{\partial \hat{y}}$。
2. 计算 $\frac{\partial \hat{y}}{\partial z}$，将两个导数相乘并化简。
3. 证明最终结果 $\frac{\partial \ell}{\partial z}=\hat{y}-y$。解释为什么这种简化对实现有用。
4. 解释当对 $y=0$ 的样本预测过高时，$\hat{y}-y$ 会发生什么。解释当对 $y=1$ 的样本预测过低时，$\hat{y}-y$ 会发生什么。

---

## 标准解答

### 第1题

**计算 $\frac{\partial \ell}{\partial \hat{y}}$：**

$$
\ell = -\left[y\log(\hat{y}) + (1-y)\log(1-\hat{y})\right]
$$

对 $\hat{y}$ 求导，利用 $\frac{d}{d\hat{y}}\log(\hat{y}) = \frac{1}{\hat{y}}$ 和 $\frac{d}{d\hat{y}}\log(1-\hat{y}) = \frac{-1}{1-\hat{y}}$：

$$
\frac{\partial \ell}{\partial \hat{y}} = -\left[\frac{y}{\hat{y}} - \frac{1-y}{1-\hat{y}}\right] = -\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}}
$$

---

### 第2题

**计算 $\frac{\partial \hat{y}}{\partial z}$ 并化简两者之积：**

Sigmoid 导数：

$$
\frac{\partial \hat{y}}{\partial z} = \hat{y}(1-\hat{y})
$$

（推导：令 $u = 1 + e^{-z}$，则 $\hat{y} = u^{-1}$，$\frac{d\hat{y}}{dz} = \frac{e^{-z}}{(1+e^{-z})^2} = \hat{y}(1-\hat{y})$）

两者之积：

$$
\frac{\partial \ell}{\partial z} = \frac{\partial \ell}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z}
= \left(-\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}}\right) \cdot \hat{y}(1-\hat{y})
$$

展开：

$$
= -y(1-\hat{y}) + (1-y)\hat{y}
= -y + y\hat{y} + \hat{y} - y\hat{y}
= \hat{y} - y
$$

---

### 第3题

**最终结果与实现意义：**

$$
\boxed{\frac{\partial \ell}{\partial z} = \hat{y} - y}
$$

**推导过程验证：**

展开步骤整理如下：
1. $-y(1-\hat{y}) = -y + y\hat{y}$
2. $(1-y)\hat{y} = \hat{y} - y\hat{y}$
3. 相加：$-y + y\hat{y} + \hat{y} - y\hat{y} = \hat{y} - y$ ✓

**对实现的好处：**

1. **代码极简**：无需分别实现 $\frac{\partial \ell}{\partial \hat{y}}$ 和 $\frac{\partial \hat{y}}{\partial z}$ 再相乘，只需一行 `grad_z = y_hat - y`
2. **数值稳定**：避免了 $\log(\hat{y})$ 在 $\hat{y} \to 0$ 时的数值问题。若把 sigmoid 和 BCE 组合为一个函数（如 `sigmoid_cross_entropy_with_logits`），可以在 logit 层面直接计算，完全绕过对 $\hat{y}$ 取对数
3. **直觉清晰**：梯度等于"预测误差"，$\hat{y}-y$ 直接表示模型预测偏差的方向和大小，便于调试和理解

---

### 第4题

**对 $y=0$ 样本预测过高时：**

设 $y=0$，模型预测 $\hat{y} = 0.9$（过高，应该接近 0）：

$$
\hat{y} - y = 0.9 - 0 = +0.9 > 0
$$

梯度为正，梯度下降时 $z \leftarrow z - \eta \cdot (+0.9)$，即**减小 logit $z$**，从而减小 sigmoid 输出 $\hat{y}$，将预测值推向 0（正确方向）。

惩罚强度正比于 $\hat{y}$ 的大小：预测越自信且错误（$\hat{y}$ 越接近 1），梯度越大，更新幅度越大。

**对 $y=1$ 样本预测过低时：**

设 $y=1$，模型预测 $\hat{y} = 0.1$（过低，应该接近 1）：

$$
\hat{y} - y = 0.1 - 1 = -0.9 < 0
$$

梯度为负，梯度下降时 $z \leftarrow z - \eta \cdot (-0.9)$，即**增大 logit $z$**，从而增大 sigmoid 输出 $\hat{y}$，将预测值推向 1（正确方向）。

惩罚强度正比于 $(1-\hat{y})$ 的大小：预测越自信且错误（$\hat{y}$ 越接近 0），梯度越负（绝对值越大），更新幅度越大。

**总结：**
- $\hat{y} - y > 0$（预测偏高）→ 负梯度方向减小 $\hat{y}$
- $\hat{y} - y < 0$（预测偏低）→ 负梯度方向增大 $\hat{y}$
- $\hat{y} - y = 0$（预测正确）→ 无更新
- 误差越大，更新幅度越大，自动实现了"难例优先"的效果
