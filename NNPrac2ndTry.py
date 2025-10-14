import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# 1. 加载数据
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(x_train.shape[0], -1) / 255.0  # (60000, 784)
x_test = x_test.reshape(x_test.shape[0], -1) / 255.0     # (10000, 784)
y_train = to_categorical(y_train, 10)  # (60000, 10)
y_test = to_categorical(y_test, 10)    # (10000, 10)

# 2. 初始化参数
np.random.seed(42)
input_size = 784
hidden_size = 128#优化3：调整隐藏层神经元数量
output_size = 10
lr = 0.05##优化2：调整学习率

W1 = np.random.randn(input_size, hidden_size) * 0.01
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size) * 0.01
b2 = np.zeros((1, output_size))

# 激活函数
# def sigmoid(x): return 1 / (1 + np.exp(-x))
# def sigmoid_deriv(x): return x * (1 - x)
# def softmax(x): return np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)

# 优化4：隐藏层激活函数改为ReLU
def relu(x): return np.maximum(0, x)
def relu_deriv(x): return (x > 0).astype(float)
def softmax(x): return np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)

# 交叉熵损失
def cross_entropy(y_true, y_pred):
    return -np.mean(np.sum(y_true * np.log(y_pred + 1e-8), axis=1))

# 3. 训练
epochs =20#①优化一：epochs增加，acc增加
batch_size = 150

for epoch in range(epochs):
    for i in range(0, x_train.shape[0], batch_size):
        X_batch = x_train[i:i+batch_size]
        y_batch = y_train[i:i+batch_size]

        # 前向传播
        z1 = np.dot(X_batch, W1) + b1
        a1 = relu(z1)
        z2 = np.dot(a1, W2) + b2
        y_pred = softmax(z2)

        # 反向传播
        dz2 = (y_pred - y_batch) / batch_size
        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, W2.T)
        dz1 = da1 * relu_deriv(a1)
        dW1 = np.dot(X_batch.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # 更新参数
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    # 每个 epoch 打印一次损失
    loss = cross_entropy(y_batch, y_pred)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")

# 4. 测试准确率
z1 = np.dot(x_test, W1) + b1
a1 = relu(z1)
z2 = np.dot(a1, W2) + b2
y_pred = softmax(z2)
acc = np.mean(np.argmax(y_pred, axis=1) == np.argmax(y_test, axis=1))
print("测试集准确率:", acc)