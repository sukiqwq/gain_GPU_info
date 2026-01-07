import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class BranchDNN(nn.Module):
    def __init__(self, brand_input_size, launch_year_input_size, other_features_input_size, hidden_size, output_size):
        super(BranchDNN, self).__init__()
        # 分支A: 品牌和发布年份
        self.branch_a = nn.Sequential(
            nn.Linear(brand_input_size + launch_year_input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU()
        )

        # 分支B: 其他特性
        self.branch_b = nn.Sequential(
            nn.Linear(other_features_input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU()
        )

        # 合并分支后的层
        self.combined = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),  # 从两个分支合并
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_size)
        )

    def forward(self, x_a, x_b):
        x_a = self.branch_a(x_a)
        x_b = self.branch_b(x_b)
        x_combined = torch.cat((x_a, x_b), dim=1)
        output = self.combined(x_combined)
        return output



class AdvancedBranchDNN(nn.Module):
    def __init__(self, brand_input_size, launch_year_input_size, core_features_size, tbp_mprocess_size=2, output_size=1):
        super(AdvancedBranchDNN, self).__init__()

        # 分支A: 品牌和发布年份
        self.branch_a = nn.Sequential(
            nn.Linear(brand_input_size + launch_year_input_size, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU()
        )

        # 分支B: 核心性能参数（如CoreClock、BoostClock等）
        self.branch_b = nn.Sequential(
            nn.Linear(core_features_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )

        # 分支C: 处理TBP和MProcess
        self.branch_c = nn.Sequential(
            nn.Linear(tbp_mprocess_size, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU()
        )

        # 合并分支后的层
        self.combined = nn.Sequential(
            nn.Linear(4 + 8 + 4, 16),  # 合并A、B、C分支的输出
            nn.ReLU(),
            nn.Linear(16, output_size)
        )

    def forward(self, x_a, x_b, x_c):
        out_a = self.branch_a(x_a)
        out_b = self.branch_b(x_b)
        out_c = self.branch_c(x_c)

        # 合并各分支的输出
        x_combined = torch.cat((out_a, out_b, out_c), dim=1)

        # 经过合并后的层得到最终输出
        output = self.combined(x_combined)
        return output