import numpy as np
import torch
from torch.utils.data import Dataset


def within_range_percentage(targets, predictions, percentage=0.1):
    """
    计算预测值在目标值指定百分比范围内的比例。

    参数:
    targets -- 真实值数组
    predictions -- 预测值数组
    percentage -- 允许的百分比误差范围

    返回:
    within_range -- 在误差范围内的预测值的比例
    """
    lower_bound = targets * (1 - percentage)
    upper_bound = targets * (1 + percentage)
    within_range = np.logical_and(predictions >= lower_bound, predictions <= upper_bound)

    return np.mean(within_range)

class CustomDataset(Dataset):
    def __init__(self, X_brand_launch, X_other, y):
        self.X_brand_launch = X_brand_launch
        self.X_other = X_other
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_brand_launch[idx], self.X_other[idx], self.y[idx]

