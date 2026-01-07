import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import joblib

# 加载模型
model = torch.load('complete_model.pth')
scaler_X_other = joblib.load('scaler_X_other.gz')
scaler_launch_year = joblib.load('scaler_launch_year.gz')
brand_dummies_columns = joblib.load('brand_dummies_columns.pkl')

# 设置为评估模式
model.eval()

df_test = ''
# 函数加载和预处理测试数据
def load_and_preprocess_test_data(filename):
    global df_test
    df_test = pd.read_csv(filename)
    # df_test = df_test[df_test['Brand'] != 'Intel']
    # df_test = df_test[df_test['Passmark'] >= 1000]
    df_test['LaunchDate'] = pd.to_datetime(df_test['LaunchDate']).dt.year
    df_test = df_test.sort_values('LaunchDate')

    brand_dummies_test = pd.get_dummies(df_test['Brand'])
    brand_dummies_test = brand_dummies_test.reindex(columns=brand_dummies_columns, fill_value=0)

    launch_year_test = df_test['LaunchDate'].values.reshape(-1, 1)
    X_other_test = df_test.drop(['Brand', 'LaunchDate', 'Passmark', 'Name', 'MemType'], axis=1).values

    launch_year_test_scaled = scaler_launch_year.transform(launch_year_test)
    X_other_test_scaled = scaler_X_other.transform(X_other_test)

    brand_launch_tensor_test = torch.tensor(np.hstack([brand_dummies_test.values, launch_year_test_scaled]), dtype=torch.float32)
    other_features_tensor_test = torch.tensor(X_other_test_scaled, dtype=torch.float32)
    print("True Passmark:")
    print(df_test['Passmark'].values)
    print(launch_year_test.shape)
    print(X_other_test.shape)
    return brand_launch_tensor_test, other_features_tensor_test

# 加载和预处理测试数据
brand_launch_tensor_test, other_features_tensor_test = load_and_preprocess_test_data('GPU_test.csv')

# 创建 DataLoader
test_dataset = TensorDataset(brand_launch_tensor_test, other_features_tensor_test)
test_loader = DataLoader(dataset=test_dataset, batch_size=16, shuffle=False)

# 进行预测
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
all_predictions_test = []
with torch.no_grad():
    for X_brand_launch_batch, X_other_batch in test_loader:
        X_brand_launch_batch = X_brand_launch_batch.to(device)
        X_other_batch = X_other_batch.to(device)
        outputs = model(X_brand_launch_batch, X_other_batch)
        all_predictions_test.extend(outputs.cpu().numpy())

# 输出预测结果
all_predictions_test = np.array(all_predictions_test).flatten()  # 确保平铺预测结果
print("Predicted Passmark:")
print(all_predictions_test)

# 画图
import matplotlib.pyplot as plt
# 画图
plt.figure(figsize=(10, 6))
df_test = pd.read_csv('GPU_test.csv')
plt.xlabel('GPU Name')
plt.ylabel('Passmark')
plt.xticks(rotation=45)  # 旋转X轴标签以便阅读
# 真实值的绘制，使用蓝色'o-'标记
true_line, = plt.plot(df_test['Name'], df_test['Passmark'].values, 'o-', label='True Passmark')
# 在每个真实值点上标注数据
for i, txt in enumerate(df_test['Passmark'].values):
    plt.annotate(txt, (df_test['Name'][i], df_test['Passmark'].values[i]), textcoords="offset points", xytext=(0,10), ha='center', color='blue')

# 预测值的绘制，使用红色's-'标记
predicted_line, = plt.plot(df_test['Name'], all_predictions_test, 's-',  label='Predicted Passmark')
# 在每个预测值点上标注数据
for i, txt in enumerate(all_predictions_test):
    plt.annotate(int(txt), (df_test['Name'][i], all_predictions_test[i]), textcoords="offset points", xytext=(0,-15), ha='center', color='orange')

plt.xlabel('GPU Name')
plt.legend()
plt.tight_layout()  # 自动调整子图参数, 使之填充整个图像区域
plt.show()
# 输出预测结果


