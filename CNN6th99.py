import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ===================== 1. 加载数据与预处理 =====================
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 1.1 数据归一化
# 像素值从 0-255 缩放到 0.0-1.0
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# 1.2 调整数据形状以适应 CNN (卷积层需要 [样本数, 高度, 宽度, 通道数])
# MNIST 是灰度图，通道数为 1
x_train = np.expand_dims(x_train, -1)  # (60000, 28, 28, 1)
x_test = np.expand_dims(x_test, -1)  # (10000, 28, 28, 1)
input_shape = (28, 28, 1)

# 1.3 One-hot编码
num_classes = 10
y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)

# ===================== 2. 定义 CNN 模型结构 =====================
# 这是一个典型的用于 MNIST 的小型 LeNet-like CNN 结构

model = Sequential([
    # 卷积层 1
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape),
    # 池化层 1
    MaxPooling2D(pool_size=(2, 2)),

    # 卷积层 2
    Conv2D(64, kernel_size=(3, 3), activation='relu'),
    # 池化层 2
    MaxPooling2D(pool_size=(2, 2)),

    # Dropout (防止过拟合，类似于您的FNN代码)
    Dropout(0.25),

    # 扁平化（将 2D 特征图转换为 1D 向量，连接到全连接层）
    Flatten(),

    # 全连接层 (DNN/FNN 部分)
    Dense(128, activation='relu'),

    # Dropout
    Dropout(0.5),

    # 输出层
    Dense(num_classes, activation='softmax')
])

# 打印模型结构
model.summary()

# ===================== 3. 编译模型 =====================
model.compile(optimizer='adam',
              loss='categorical_crossentropy',  # 交叉熵损失
              metrics=['accuracy'])

# ===================== 4. 训练模型 =====================
batch_size = 128  # Keras/CNN 通常使用较大的 Batch Size
epochs = 15  # 减少 Epochs，因为 CNN 收敛更快

print("\n--- 开始训练 CNN ---")
history = model.fit(x_train, y_train,
                    batch_size=batch_size,
                    epochs=epochs,
                    verbose=1,
                    validation_data=(x_test, y_test))

# ===================== 5. 评估模型 =====================
print("\n--- 模型评估 ---")
score = model.evaluate(x_test, y_test, verbose=0)
print(f"测试集损失 (Loss): {score[0]:.4f}")
print(f"测试集准确率 (Accuracy): {score[1]:.4f}")