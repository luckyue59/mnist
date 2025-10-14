import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

#ver4的4层神经网络版本（加了一层

# ===================== 1. 加载数据 =====================
(x_train, y_train), (x_test, y_test) = mnist.load_data()
# 数据归一化
x_train = x_train.reshape(x_train.shape[0], -1) / 255.0  # (60000, 784)
x_test = x_test.reshape(x_test.shape[0], -1) / 255.0  # (10000, 784)
# One-hot编码
y_train = to_categorical(y_train, 10)  # (60000, 10)
y_test = to_categorical(y_test, 10)  # (10000, 10)

# ===================== 2. 初始化参数 (增加隐藏层3) =====================
np.random.seed(42)
input_size = 784
hidden_size1 = 256  # 第一隐藏层
hidden_size2 = 128  # 第二隐藏层
hidden_size3 = 64   # 新增：第三隐藏层
output_size = 10
lr = 0.05
epochs = 20
batch_size = 150

# He初始化（适合ReLU）
W1 = np.random.randn(input_size, hidden_size1) * np.sqrt(2. / input_size)
b1 = np.zeros((1, hidden_size1))
W2 = np.random.randn(hidden_size1, hidden_size2) * np.sqrt(2. / hidden_size1)
b2 = np.zeros((1, hidden_size2))
W3 = np.random.randn(hidden_size2, hidden_size3) * np.sqrt(2. / hidden_size2) # W3连接 H2 -> H3
b3 = np.zeros((1, hidden_size3))
W4 = np.random.randn(hidden_size3, output_size) * np.sqrt(2. / hidden_size3)  # 新增：W4连接 H3 -> Output
b4 = np.zeros((1, output_size))                                             # 新增：b4

# ===================== 3. 激活与损失函数 (不变) =====================
def relu(x):
    return np.maximum(0, x)


def relu_deriv(x):
    return (x > 0).astype(float)


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))  # 防止溢出
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def cross_entropy(y_true, y_pred):
    return -np.mean(np.sum(y_true * np.log(y_pred + 1e-8), axis=1))


# ===================== 4. Dropout函数 (不变) =====================
def dropout(a, drop_prob):
    # 注意：此处未对结果进行缩放 (即 a *= 1 / (1 - drop_prob))，但反向传播时也不缩放，
    # 效果上等价于测试时进行缩放，只是更规范的做法是在前向传播时进行缩放（Inverted Dropout）
    mask = (np.random.rand(*a.shape) > drop_prob).astype(float)
    return a * mask, mask


# ===================== 5. 训练 =====================
# Dropout 概率
drop_prob = 0.2

for epoch in range(epochs):
    for i in range(0, x_train.shape[0], batch_size):
        X_batch = x_train[i:i + batch_size]
        y_batch = y_train[i:i + batch_size]

        # ---------- 前向传播 (增加 H3 层) ----------
        # 第一层 (H1)
        z1 = np.dot(X_batch, W1) + b1
        a1 = relu(z1)
        a1_drop, mask1 = dropout(a1, drop_prob)

        # 第二层 (H2)
        z2 = np.dot(a1_drop, W2) + b2
        a2 = relu(z2)
        a2_drop, mask2 = dropout(a2, drop_prob)

        # 第三层 (H3) <-- 新增
        z3 = np.dot(a2_drop, W3) + b3
        a3 = relu(z3)
        a3_drop, mask3 = dropout(a3, drop_prob)

        # 输出层 (Output)
        z4 = np.dot(a3_drop, W4) + b4 # 连接的是 a3_drop, 权重是 W4
        y_pred = softmax(z4)

        # ---------- 反向传播 (增加 H3 层的梯度计算) ----------
        # 输出层梯度 (与 y_pred - y_batch 相关)
        dz4 = (y_pred - y_batch) / batch_size
        dW4 = np.dot(a3_drop.T, dz4) # dW4 = a3_drop.T * dz4
        db4 = np.sum(dz4, axis=0, keepdims=True) # db4 = sum(dz4)

        # 第三隐藏层梯度 (H3) <-- 新增
        da3_drop = np.dot(dz4, W4.T)
        # Dropout反向传播
        da3 = da3_drop * mask3
        dz3 = da3 * relu_deriv(a3) # relu_deriv(a3) = relu_deriv(z3)
        dW3 = np.dot(a2_drop.T, dz3)
        db3 = np.sum(dz3, axis=0, keepdims=True)

        # 第二隐藏层梯度 (H2)
        da2_drop = np.dot(dz3, W3.T) # W3是连接H2->H3的权重
        # Dropout反向传播
        da2 = da2_drop * mask2
        dz2 = da2 * relu_deriv(a2)
        dW2 = np.dot(a1_drop.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # 第一隐藏层梯度 (H1)
        da1_drop = np.dot(dz2, W2.T)
        # Dropout反向传播
        da1 = da1_drop * mask1
        dz1 = da1 * relu_deriv(a1)
        dW1 = np.dot(X_batch.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # ---------- 参数更新 ----------
        W4 -= lr * dW4 # 新增 W4
        b4 -= lr * db4 # 新增 b4
        W3 -= lr * dW3
        b3 -= lr * db3
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    # ---------- 每个epoch打印损失 ----------
    loss = cross_entropy(y_batch, y_pred)
    print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss:.4f}")

# ===================== 6. 测试准确率 (增加 H3 层的前向计算) =====================
# 测试时不需要Dropout
z1 = np.dot(x_test, W1) + b1
a1 = relu(z1)

z2 = np.dot(a1, W2) + b2
a2 = relu(z2)

z3 = np.dot(a2, W3) + b3 # 新增 H3 层前向计算
a3 = relu(z3)

z4 = np.dot(a3, W4) + b4 # 原来的 z3 变为 z4
y_pred = softmax(z4)

acc = np.mean(np.argmax(y_pred, axis=1) == np.argmax(y_test, axis=1))
print("测试集准确率:", acc)