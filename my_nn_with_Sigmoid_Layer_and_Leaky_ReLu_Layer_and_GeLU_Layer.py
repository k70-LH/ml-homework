import numpy as np
import pandas as pd

# 固定你的MNIST文件绝对路径，直接用，不用改
MNIST_TRAIN_PATH = r"C:\Users\LH816\Desktop\ml-homework\mnist_train.csv"
MNIST_TEST_PATH = r"C:\Users\LH816\Desktop\ml-homework\mnist_test.csv"

class Layer:
    def forward(self, x):
        return x
    def backward(self, grad):
        return grad

# 1. Sigmoid激活层
class SigmoidLayer(Layer):
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # 防溢出
        return self.out
    def backward(self, grad):
        return grad * self.out * (1 - self.out)

# 2. LeakyReLU激活层
class LeakyReLULayer(Layer):
    def __init__(self, alpha=0.01):
        self.alpha = alpha
    def forward(self, x):
        self.x = x
        return np.maximum(self.alpha * x, x)
    def backward(self, grad):
        return grad * np.where(self.x > 0, 1, self.alpha)

# 3. GeLU激活层（高斯误差线性单元）
class GeLULayer(Layer):
    def forward(self, x):
        self.x = x
        sqrt_2_over_pi = np.sqrt(2 / np.pi)
        return 0.5 * x * (1 + np.tanh(sqrt_2_over_pi * (x + 0.044715 * x**3)))
    def backward(self, grad):
        x = self.x
        sqrt_2_over_pi = np.sqrt(2 / np.pi)
        tanh_term = np.tanh(sqrt_2_over_pi * (x + 0.044715 * x**3))
        gelu_grad = 0.5 * (1 + tanh_term) + 0.5 * x * (1 - tanh_term**2) * sqrt_2_over_pi * (1 + 3*0.044715 * x**2)
        return grad * gelu_grad

# 全连接层
class Dense(Layer):
    def __init__(self, in_dim, out_dim, lr=0.01):
        self.lr = lr
        # He初始化，防止梯度消失
        self.W = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros(out_dim)
    def forward(self, x):
        self.x = x
        return np.dot(x, self.W) + self.b
    def backward(self, grad):
        dW = np.dot(self.x.T, grad)
        db = np.sum(grad, axis=0)
        dx = np.dot(grad, self.W.T)
        # 参数更新
        self.W -= self.lr * dW
        self.b -= self.lr * db
        return dx

# 加载MNIST数据集
def load_mnist():
    print("正在加载MNIST数据集...")
    train_data = pd.read_csv(MNIST_TRAIN_PATH)
    test_data = pd.read_csv(MNIST_TEST_PATH)
    
    y_train = train_data.iloc[:, 0].values
    X_train = train_data.iloc[:, 1:].values / 255.0  # 归一化到0-1
    y_test = test_data.iloc[:, 0].values
    X_test = test_data.iloc[:, 1:].values / 255.0
    
    print(f"训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}")
    return X_train, y_train, X_test, y_test

# Softmax+交叉熵损失
def softmax_crossentropy(logits, labels):
    batch_size = logits.shape[0]
    # 数值稳定处理
    logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_shifted)
    softmax = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    
    # 计算损失
    one_hot = np.zeros_like(softmax)
    one_hot[np.arange(batch_size), labels] = 1
    loss = -np.sum(one_hot * np.log(softmax + 1e-9)) / batch_size
    
    # 计算梯度
    grad = (softmax - one_hot) / batch_size
    return loss, grad

# 前向传播
def forward(network, X):
    activations = []
    input = X
    for layer in network:
        input = layer.forward(input)
        activations.append(input)
    return activations

# 预测
def predict(network, X):
    logits = forward(network, X)[-1]
    return np.argmax(logits, axis=1)

# 训练函数
def train(network, X, y):
    activations = forward(network, X)
    logits = activations[-1]
    loss, grad = softmax_crossentropy(logits, y)
    # 反向传播
    for layer in reversed(network):
        grad = layer.backward(grad)
    return loss

# 主训练流程
def train_mnist():
    X_train, y_train, X_test, y_test = load_mnist()
    
    # 网络结构：Dense + 三种激活层（完全满足作业要求）
    network = [
        Dense(784, 128, lr=0.01),
        GeLULayer(),          # 第一层用GeLU
        Dense(128, 64, lr=0.01),
        LeakyReLULayer(alpha=0.01),  # 第二层用LeakyReLU
        Dense(64, 32, lr=0.01),
        SigmoidLayer(),       # 第三层用Sigmoid
        Dense(32, 10, lr=0.01)
    ]
    
    print("\n网络结构:")
    for i, layer in enumerate(network):
        if isinstance(layer, Dense):
            print(f"Layer {i}: Dense ({layer.W.shape[0]} -> {layer.W.shape[1]})")
        else:
            print(f"Layer {i}: {layer.__class__.__name__}")
    
    # 超参数
    epochs = 20
    batch_size = 64
    n_samples = X_train.shape[0]
    
    print(f"\n开始训练，共{epochs}轮，批次大小{batch_size}...")
    for epoch in range(epochs):
        # 打乱数据
        indices = np.random.permutation(n_samples)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]
        total_loss = 0
        
        # 小批量SGD
        for i in range(0, n_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            loss = train(network, X_batch, y_batch)
            total_loss += loss * len(X_batch)
        
        avg_loss = total_loss / n_samples
        # 计算准确率
        train_acc = np.mean(predict(network, X_train[:1000]) == y_train[:1000])
        test_acc = np.mean(predict(network, X_test) == y_test)
        
        print(f"Epoch {epoch+1}/{epochs} | 平均损失: {avg_loss:.4f} | 训练准确率: {train_acc:.4f} | 测试准确率: {test_acc:.4f}")
    
    print("\n训练完成！最终测试准确率:", test_acc)
    return network

if __name__ == "__main__":
    # 先验证三个激活层已实现
    print("="*50)
    print("已实现三种激活层：SigmoidLayer, LeakyReLULayer, GeLULayer")
    print("="*50)
    # 开始训练MNIST
    train_mnist()