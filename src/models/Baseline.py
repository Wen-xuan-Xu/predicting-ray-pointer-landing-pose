#%%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

Testdf_df = pd.read_csv('../Data/train_data_preprocessed_evaluation.csv',header=0)

def calculate_angular_error(row):
    position = row[['HandPositionX', 'HandPositionY', 'HandPositionZ']].values
    direction = row[['HandForwardVX', 'HandForwardVY', 'HandForwardVZ']].values

    # 计算完美方向
    perfect_direction = row[['TargetLocationX', 'TargetLocationY', 'TargetLocationZ']].values - position
    perfect_direction = perfect_direction / np.linalg.norm(perfect_direction)
    # 计算角度误差
    angular_error = np.arccos(np.clip(np.dot(perfect_direction, direction), -1.0, 1.0))
    angular_error = np.degrees(angular_error)
    return angular_error

# 应用计算函数到每行
Testdf_df['Angular_Error'] = Testdf_df.apply(calculate_angular_error, axis=1)
# 显示结果
print(Testdf_df[['Angular_Error']].head())

#%%
import pandas as pd
import numpy as np

# Progress points to calculate
progress_points = np.array([20, 30, 40, 50, 60, 70, 80, 90, 100])

# Function to find the closest row for each progress point
def find_closest(group, progress_points):
    differences = group['ProgressofTask'].values[:, None] - progress_points
    min_indices = np.abs(differences).argmin(axis=0)
    print(min_indices)
    return pd.Series(group.iloc[min_indices]['Angular_Error'].values)

#get the first group
average_angular_errors= Testdf_df.groupby(['ParticipantID', 'BlockID', 'TrialID']).apply(find_closest, progress_points=progress_points)

# average_angular_errors = average_angular_errors.mean()

# print("Average Angular Errors for each of the last 10 positions:", average_angular_errors)

#%%
print(average_angular_errors)
#%%
print(average_angular_errors.mean())
print(average_angular_errors.std())
print(average_angular_errors.sem())


# import numpy as np
# import pandas as pd
#
# # 假设 average_angular_errors 是包含多列数据的 DataFrame
#
# # 计算每列的标准差
# std_devs = average_angular_errors.std()
#
# # 获取每列的样本数量
# sample_sizes = average_angular_errors.count()
#
# # 计算标准误差
# standard_errors = std_devs / np.sqrt(sample_sizes)
#
# # 输出结果
# print("标准误差：")
# print(standard_errors)
# print(std_devs)












