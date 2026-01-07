import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
from Dnn_model import BranchDNN
from util import CustomDataset, within_range_percentage
import joblib


def data_init():
    df = pd.read_csv('GPU_train.csv')
    df = df[df['Brand'] != 'Intel']
    df = df[df['Passmark'] >= 1000]
    brand_dummies = pd.get_dummies(df['Brand'])
    df['LaunchDate'] = pd.to_datetime(df['LaunchDate']).dt.year
    df = df.sort_values('LaunchDate')

    launch_year = df['LaunchDate'].values.reshape(-1, 1)
    X_other = df.drop(['Brand', 'LaunchDate', 'Passmark', 'Name', 'MemType'], axis=1).values

    scaler_X_other = StandardScaler()
    X_other_scaled = scaler_X_other.fit_transform(X_other)
    scaler_launch_year = StandardScaler()
    launch_year_scaled = scaler_launch_year.fit_transform(launch_year)

    brand_launch_tensor = torch.tensor(np.hstack([brand_dummies.values, launch_year_scaled]), dtype=torch.float32)
    other_features_tensor = torch.tensor(X_other_scaled, dtype=torch.float32)
    labels_tensor = torch.tensor(df['Passmark'].values.reshape(-1, 1), dtype=torch.float32)

    joblib.dump(scaler_X_other, 'scaler_X_other.gz')
    joblib.dump(scaler_launch_year, 'scaler_launch_year.gz')
    joblib.dump(brand_dummies.columns.tolist(), 'brand_dummies_columns.pkl')

    return brand_launch_tensor, other_features_tensor, labels_tensor, brand_dummies.shape[1], X_other.shape[1]


def train_and_evaluate(brand_launch_tensor, other_features_tensor, labels_tensor, brand_input_size,
                       other_features_input_size, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    model = BranchDNN(brand_input_size, 1, other_features_input_size, 512, output_size=1).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.04566255832364077)

    for train_idx, test_idx in tscv.split(brand_launch_tensor):
        train_dataset = CustomDataset(brand_launch_tensor[train_idx], other_features_tensor[train_idx],
                                      labels_tensor[train_idx])
        test_dataset = CustomDataset(brand_launch_tensor[test_idx], other_features_tensor[test_idx],
                                     labels_tensor[test_idx])

        train_loader = DataLoader(dataset=train_dataset, batch_size=16, shuffle=True)
        test_loader = DataLoader(dataset=test_dataset, batch_size=16, shuffle=False)

        for epoch in range(300):  # 可以根据需要调整epoch数量
            model.train()
            total_loss = 0
            for batch in train_loader:
                X_brand_launch_batch, X_other_batch, y_batch = batch
                X_brand_launch_batch = X_brand_launch_batch.to(device)
                X_other_batch = X_other_batch.to(device)
                y_batch = y_batch.to(device)

                outputs = model(X_brand_launch_batch, X_other_batch)
                loss = criterion(outputs, y_batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            print(f'Fold: Training epoch [{epoch + 1}], Loss: {avg_loss:.4f}')

        # Evaluate the model on the test set
        model.eval()
        predictions, targets = [], []
        with torch.no_grad():
            total_test_loss = 0
            for batch in test_loader:
                X_brand_launch_batch, X_other_batch, y_batch = batch
                X_brand_launch_batch = X_brand_launch_batch.to(device)
                X_other_batch = X_other_batch.to(device)
                y_batch = y_batch.to(device)
                outputs = model(X_brand_launch_batch, X_other_batch)
                loss = criterion(outputs, y_batch)
                total_test_loss += loss.item()

                predictions.extend(outputs.detach().cpu().numpy())
                targets.extend(y_batch.detach().cpu().numpy())

            avg_test_loss = total_test_loss / len(test_loader)
            accuracy = within_range_percentage(np.array(targets), np.array(predictions), percentage=0.1)
            print(f'Fold: Test Loss: {avg_test_loss:.4f}, Accuracy within range: {accuracy * 100:.2f}%')

        torch.save(model.state_dict(), f'model_fold_state_{train_idx[-1]}.pth')


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
brand_launch_tensor, other_features_tensor, labels_tensor, brand_input_size, other_features_input_size = data_init()
train_and_evaluate(brand_launch_tensor, other_features_tensor, labels_tensor, brand_input_size,
                   other_features_input_size)
