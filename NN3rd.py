import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# ===================== 1. 加载与预处理数据 =====================
#chatgpt版 3层神经网络
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(x_train.shape[0], -1) / 255.0  # (60000, 784)
x_test = x_test.reshape(x_test.shape[0], -1) / 255.0     # (10000, 784)
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# ===================== 2. 初始化参数 =====================
np.random.seed(42)
input_size = 784
hidden_size1 = 256   # 第一隐藏层神经元数量（原128，可加大）
hidden_size2 = 128   # 第二隐藏层神经元数量
output_size = 10
lr = 0.05
epochs = 20
batch_size = 150

# 权重与偏置
W1 = np.random.randn(input_size, hidden_size1) * 0.01
b1 = np.zeros((1, hidden_size1))
W2 = np.random.randn(hidden_size1, hidden_size2) * 0.01
b2 = np.zeros((1, hidden_size2))
W3 = np.random.randn(hidden_size2, output_size) * 0.01
b3 = np.zeros((1, output_size))

# ===================== 3. 激活与损失函数 =====================
def relu(x): return np.maximum(0, x)
def relu_deriv(x): return (x > 0).astype(float)
def softmax(x): return np.exp(x - np.max(x, axis=1, keepdims=True)) / np.sum(np.exp(x - np.max(x, axis=1, keepdims=True)), axis=1, keepdims=True)
def cross_entropy(y_true, y_pred):
    return -np.mean(np.sum(y_true * np.log(y_pred + 1e-8), axis=1))

# ===================== 4. 训练 =====================
for epoch in range(epochs):
    for i in range(0, x_train.shape[0], batch_size):
        X_batch = x_train[i:i+batch_size]
        y_batch = y_train[i:i+batch_size]

        # ---------- 前向传播 ----------
        z1 = np.dot(X_batch, W1) + b1
        a1 = relu(z1)

        z2 = np.dot(a1, W2) + b2
        a2 = relu(z2)

        z3 = np.dot(a2, W3) + b3
        y_pred = softmax(z3)

        # ---------- 反向传播 ----------
        dz3 = (y_pred - y_batch) / batch_size
        dW3 = np.dot(a2.T, dz3)
        db3 = np.sum(dz3, axis=0, keepdims=True)

        da2 = np.dot(dz3, W3.T)
        dz2 = da2 * relu_deriv(a2)
        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, W2.T)
        dz1 = da1 * relu_deriv(a1)
        dW1 = np.dot(X_batch.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # ---------- 参数更新 ----------
        W3 -= lr * dW3
        b3 -= lr * db3
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    # ---------- 每个 epoch 打印一次损失 ----------
    loss = cross_entropy(y_batch, y_pred)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")

# ===================== 5. 测试准确率 =====================
z1 = np.dot(x_test, W1) + b1
a1 = relu(z1)
z2 = np.dot(a1, W2) + b2
a2 = relu(z2)
z3 = np.dot(a2, W3) + b3
y_pred = softmax(z3)

acc = np.mean(np.argmax(y_pred, axis=1) == np.argmax(y_test, axis=1))
print("测试集准确率:", acc)
