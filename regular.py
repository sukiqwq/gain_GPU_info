from sklearn.linear_model import ElasticNet, Lasso
from sklearn.metrics import mean_squared_error
from math import sqrt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def within_tolerance_accuracy(y_true, y_pred, tolerance=0.05):
    """
    计算预测值在真实值给定容忍度范围内的比例。
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    lower_bound = y_true * (1 - tolerance)
    upper_bound = y_true * (1 + tolerance)
    correct_predictions = (y_pred >= lower_bound) & (y_pred <= upper_bound)
    accuracy = np.mean(correct_predictions)
    return accuracy

from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
from math import sqrt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


# 加载数据
df = pd.read_csv('GPU_info.csv')
df['LaunchDate'] = pd.to_datetime(df['LaunchDate'])
df = df.sort_values('LaunchDate')

# 选择特征和标签
X = df.drop(['Name', 'Brand', 'LaunchDate', 'Passmark', 'MemType'], axis=1).values
y = df['Passmark'].values

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 初始化 SVR 模型
# 使用 RBF（径向基函数）作为核函数
svr = SVR(kernel='rbf', C=2.0, epsilon=0.1)

# 训练模型
svr.fit(X_train, y_train)

# 进行预测
y_pred = svr.predict(X_test)

# 计算RMSE
rmse = sqrt(mean_squared_error(y_test, y_pred))
print(f'RMSE: {rmse}')

# 评估准确度
accuracy = within_tolerance_accuracy(y_test, y_pred, tolerance=0.1)
print(f'Accuracy within tolerance: {accuracy}')
