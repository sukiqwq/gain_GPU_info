import numpy as np
import optuna
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from Dnn_train import init_model, data_init
from util import within_range_percentage

def objective(trial):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 确保 data_init 正确处理返回所有必要的参数
    train_loader, test_loader, brand_input_size, launch_year_input_size, other_features_input_size, brand_dummies, X_other, x_core, x_tm = data_init()
    core_features_size = x_core.shape[1]
    tbp_mprocess_size = x_tm.shape[1]
    # 提出超参数建议
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-1)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64, 128])
    hidden_units = trial.suggest_int('hidden_units', 8, 512)

    # 初始化模型
    model = init_model('AdvancedBranchDNN', (brand_input_size, launch_year_input_size, core_features_size, tbp_mprocess_size), output_size=1, device=device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    all_predictions = []
    all_targets = []

    for epoch in range(300):  # 可以调整 epochs
        for batch in train_loader:
            X_brand_launch_batch, X_core_batch, X_tm_batch, y_batch = batch

            X_brand_launch_batch = X_brand_launch_batch.to(device)
            X_core_batch = X_core_batch.to(device)
            X_tm_batch = X_tm_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_brand_launch_batch, X_core_batch, X_tm_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            all_predictions.extend(outputs.detach().cpu().numpy().tolist())
            all_targets.extend(y_batch.detach().cpu().numpy().tolist())

    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    accuracy_within_range = within_range_percentage(all_targets, all_predictions, percentage=0.1)
    return accuracy_within_range

def main():
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=100, timeout=6000)  # 可调整 trials 数目和超时时间

    print("Best trial:")
    trial = study.best_trial

    print(f"Value: {trial.value}")
    print("Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")

if __name__ == "__main__":
    main()
