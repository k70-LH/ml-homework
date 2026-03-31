import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

# 固定你的文件绝对路径，直接用，不用改
SALARY_PATH = r"C:\Users\LH816\Desktop\ml-homework\Salary_Data.csv"
ADS_PATH = r"C:\Users\LH816\Desktop\ml-homework\Social_Network_Ads.csv"

class MyOwnLinearRegression:
    def __init__(self, learning_rate=0.001, n_iters=10000, regularization=None, lambda_=0.01, batch_size=8):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.regularization = regularization
        self.lambda_ = lambda_
        self.batch_size = batch_size
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for i in range(0, n_samples, self.batch_size):
                X_batch = X_shuffled[i:i+self.batch_size]
                y_batch = y_shuffled[i:i+self.batch_size]
                batch_size = X_batch.shape[0]

                y_pred = np.dot(X_batch, self.weights) + self.bias
                dw = (1 / batch_size) * np.dot(X_batch.T, (y_pred - y_batch))
                db = (1 / batch_size) * np.sum(y_pred - y_batch)

                if self.regularization == 'L1':
                    dw += (self.lambda_ / batch_size) * np.sign(self.weights)
                elif self.regularization == 'L2':
                    dw += (2 * self.lambda_ / batch_size) * self.weights

                self.weights -= self.lr * dw
                self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

class LogisticRegressionGD:
    def __init__(self, learning_rate=0.01, n_iters=1000, regularization=None, lambda_=0.01, batch_size=16):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.regularization = regularization
        self.lambda_ = lambda_
        self.batch_size = batch_size
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for i in range(0, n_samples, self.batch_size):
                X_batch = X_shuffled[i:i+self.batch_size]
                y_batch = y_shuffled[i:i+self.batch_size]
                batch_size = X_batch.shape[0]

                linear = np.dot(X_batch, self.weights) + self.bias
                y_pred = self._sigmoid(linear)

                dw = (1 / batch_size) * np.dot(X_batch.T, (y_pred - y_batch))
                db = (1 / batch_size) * np.sum(y_pred - y_batch)

                if self.regularization == 'L1':
                    dw += (self.lambda_ / batch_size) * np.sign(self.weights)
                elif self.regularization == 'L2':
                    dw += (2 * self.lambda_ / batch_size) * self.weights

                self.weights -= self.lr * dw
                self.bias -= self.lr * db

    def predict(self, X):
        linear = np.dot(X, self.weights) + self.bias
        y_pred = self._sigmoid(linear)
        return np.array([1 if i > 0.5 else 0 for i in y_pred])

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def run_linear():
    # 用固定路径读取，100%能找到
    data = pd.read_csv(SALARY_PATH)
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1/3, random_state=0)
    model = MyOwnLinearRegression(regularization='L1', lambda_=0.1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("="*50)
    print("线性回归 (L1正则 + SGD) 测试集MSE:", mean_squared_error(y_test, y_pred))
    print("="*50)

    # 可视化
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, color='red', label='训练集数据')
    plt.scatter(X_test, y_test, color='green', label='测试集数据')
    X_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    y_line = model.predict(X_line)
    plt.plot(X_line, y_line, color='blue', linewidth=2, label='拟合直线 (L1+SGD)')
    plt.title('工资 vs 工作年限 (线性回归 L1+SGD)', fontsize=14)
    plt.xlabel('工作年限 (年)', fontsize=12)
    plt.ylabel('工资', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def run_logistic():
    # 用固定路径读取，100%能找到
    data = pd.read_csv(ADS_PATH)
    X = data[["Age", "EstimatedSalary"]].values
    y = data["Purchased"].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=0)

    model = LogisticRegressionGD(regularization='L2', lambda_=0.1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("="*50)
    print("逻辑回归 (L2正则 + SGD) 测试集准确率:", accuracy_score(y_test, y_pred))
    print("="*50)

if __name__ == "__main__":
    run_linear()
    run_logistic()