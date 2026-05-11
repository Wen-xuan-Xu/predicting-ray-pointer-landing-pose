import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# 忽略的用户编号
ignored_users = {3, 6, 15, 18, 19, 20, 22}

# 需要处理的用户编号范围
user_ids = range(72, 80)
# 数据路径模板
test_dataset_path_template = '../Data/Study2Evaluation/Preprocessed/{user_id}_test_data_preprocessed_evaluation.csv'
result_path_template = '../Data/Study2Results/CrossUser/79/{user_id}_Evaluation_result.csv'

# Progress points to calculate
progress_points = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
# 保存结果的 DataFrame
final_result_df = pd.DataFrame()

def calculate_new_direction(init_direction, rotation_axis, theta_degrees):
    # 将角度从度转换为弧度
    theta = np.radians(theta_degrees)
    # 标准化初始向量和旋转轴
    init_direction = init_direction / np.linalg.norm(init_direction)
    rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)

    # 使用Rodrigues旋转公式计算旋转矩阵
    K = np.array([[0, -rotation_axis[2], rotation_axis[1]],
                  [rotation_axis[2], 0, -rotation_axis[0]],
                  [-rotation_axis[1], rotation_axis[0], 0]])
    R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * np.dot(K, K)
    # 应用旋转矩阵到初始向量
    new_direction = np.dot(R, init_direction)
    return new_direction

def calculate_new_position(initial_position, move_direction, move_distance):
    """
    根据给定的初始位置、移动方向和移动距离计算新位置。

    Args:
    initial_position (np.array): 初始位置，形如[x, y, z]的数组。
    move_direction (np.array): 移动方向向量，形如[x, y, z]的数组。
    move_distance (float): 沿着方向向量移动的距离。

    Returns:
    np.array: 新位置，形如[x, y, z]的数组。
    """
    # 标准化移动方向向量
    normalized_direction = move_direction / np.linalg.norm(move_direction)
    # 计算新位置
    new_position = initial_position + move_distance * normalized_direction
    return new_position

def check_ray_sphere_intersection(origin, direction, center, target_scale):
    """
        检查从给定原点发射的射线是否与球体相交。

        Args:
        origin (np.array): 射线的原点坐标。
        direction (np.array): 射线的方向向量，应为单位向量。
        center (np.array): 球体中心的坐标。
        target_scale (float): 球体的直径。

        Returns:
        bool: 如果射线与球体相交，返回True；否则返回False。
        """
    oc = origin - center
    r = target_scale / 2.0
    a = np.dot(direction, direction)
    b = 2.0 * np.dot(oc, direction)
    c = np.dot(oc, oc) - r * r
    discriminant = b * b - 4 * a * c
    return discriminant >= 0
def calculate_angular_error(row):
    # 计算预测位置
    Predict_position = calculate_new_position(
        row[['HandPositionX', 'HandPositionY', 'HandPositionZ']].values,
        row[['HandDirection_X', 'HandDirection_Y', 'HandDirection_Z']].values,
        row['Predicted_linear']
    )

    # 计算预测方向
    Predict_direction = calculate_new_direction(
        row[['HandForwardVX', 'HandForwardVY', 'HandForwardVZ']].values,
        row[['HandRotationAxis_X', 'HandRotationAxis_Y', 'HandRotationAxis_Z']].values,
        row['Predicted_angular']
    )

    # 计算完美方向
    perfect_direction = row[['TargetLocationX', 'TargetLocationY', 'TargetLocationZ']].values - Predict_position
    perfect_direction = perfect_direction / np.linalg.norm(perfect_direction)
    # 计算角度误差
    angular_error = np.arccos(np.clip(np.dot(perfect_direction, Predict_direction), -1.0, 1.0))
    angular_error = np.degrees(angular_error)
    return angular_error
def calculate_is_hit(row):
    Predict_position = calculate_new_position(
        row[['HandPositionX', 'HandPositionY', 'HandPositionZ']].values,
        row[['HandDirection_X', 'HandDirection_Y', 'HandDirection_Z']].values,
        row['Predicted_linear']
    )

    # 计算预测方向
    Predict_direction = calculate_new_direction(
        row[['HandForwardVX', 'HandForwardVY', 'HandForwardVZ']].values,
        row[['HandRotationAxis_X', 'HandRotationAxis_Y', 'HandRotationAxis_Z']].values,
        row['Predicted_angular']
    )
    # 检查射线是否与球体相交
    is_hit = check_ray_sphere_intersection(Predict_position, Predict_direction, row[['TargetLocationX', 'TargetLocationY', 'TargetLocationZ']].values, row['TargetScale'])
    return is_hit
def find_closest(group, progress_points):
    differences = group['ProgressOfTask'].values[:, None] - progress_points
    min_indices = np.abs(differences).argmin(axis=0)
    return pd.Series(group.iloc[min_indices]['Angular_Error'].values)
def find_closest2(df, progress_points):
    # hit_ratios = []
    # df = df.iloc[::-1]
    df = df.reset_index(drop=True)
    differences = df['ProgressOfTask'].values[:, None] - progress_points
    min_indices = np.abs(differences).argmin(axis=0)
    hit_counts = []
    for index in min_indices:
        hit_count = df.loc[index, 'Is_Hit'].sum()
        hit_counts.append(hit_count)
    return pd.Series(hit_counts)

for user_id in user_ids:
    if user_id in ignored_users:
        continue
    try:
        # 读取数据集
        test_dataset_path = test_dataset_path_template.format(user_id=user_id)
        result_path = result_path_template.format(user_id=user_id)

        Testdf_df = pd.read_csv(test_dataset_path, header=0)
        result_df = pd.read_csv(result_path, header=0)

        grouped = Testdf_df.groupby(['ParticipantID', 'BlockID', 'TrialID'])
        first_values = grouped.first()[
            ['HandPositionX', 'HandPositionY', 'HandPositionZ', 'HandForwardVX', 'HandForwardVY', 'HandForwardVZ']]

        # 将分组键（三元组）作为新的列加入到 first_values DataFrame 中
        first_values.reset_index(inplace=True)
        merged_df = pd.merge(result_df, first_values, on=['ParticipantID', 'BlockID', 'TrialID'], how='left')

        merged_df['Angular_Error'] = merged_df.apply(calculate_angular_error, axis=1)
        merged_df['Is_Hit'] = merged_df.apply(calculate_is_hit, axis=1)

        average_angular_errors = merged_df.groupby(['ParticipantID', 'BlockID', 'TrialID']).apply(find_closest,
                                                                                                  progress_points=progress_points)
        average_hit_rate = merged_df.groupby(['ParticipantID', 'BlockID', 'TrialID']).apply(find_closest2,
                                                                                            progress_points=progress_points)

        # 计算平均值
        average_angular_errors_mean = average_angular_errors.mean()
        average_hit_rate_mean = average_hit_rate.mean()

        # 创建一个 DataFrame 来存储结果
        user_result_df = pd.DataFrame({
            'userId': [user_id],
            'modality': ['HMD+HAND+EYE']
        })

        # 添加 average_angular_errors 的数据
        for i, value in enumerate(average_angular_errors_mean):
            column_name = f'0.{i + 2}average_angular_errors'
            user_result_df[column_name] = value

        # 添加 average_hit_rate 的数据
        for i, value in enumerate(average_hit_rate_mean):
            column_name = f'0.{i + 2}average_hit_rate'
            user_result_df[column_name] = value

        # 将结果添加到最终的 DataFrame
        final_result_df = pd.concat([final_result_df, user_result_df], ignore_index=True)
        print(f'User {user_id} processing completed and added to final results')

    except Exception as e:
        print(f'Error processing user {user_id}: {e}')


# 保存最终结果到 CSV 文件
final_result_csv_path = '../Data/Study2Results/CrossUser/79/MetricData.csv'
final_result_df.to_csv(final_result_csv_path, index=False)
print(f'All results saved to {final_result_csv_path}')

