from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
import numpy as np

ignored_users = {3, 6, 15, 18, 19, 20, 22}
user_ids = range(79,80)
cross_user_ids = range(72, 80)
# 模型路径
angle_model_path_template = 'model/Evaluation/Angular/{user_id}_best_model_Angular.h5'
linear_model_path_template = 'model/Evaluation/Linear/{user_id}_best_model_Linear.h5'

# 测试集合路径以及结果保存路径
test_dataset_path_template = '../Data/Study2Evaluation/Dataset/{cross_user_ids}_testdataset.csv'
result_path_template = '../Data/Study2Results/CrossUser/{user_id}/{cross_user_ids}_Evaluation_result.csv'

# %%
for user_id in user_ids:
    if user_id in ignored_users:
        continue
    try:
        # 加载模型
        angle_model_path = angle_model_path_template.format(user_id=user_id)
        linear_model_path = linear_model_path_template.format(user_id=user_id)

        model_angle = load_model(angle_model_path, compile=False)
        model_angle.compile()
        model_linear = load_model(linear_model_path, compile=False)
        model_linear.compile()

        for cross_user_id in cross_user_ids:
            if cross_user_id in ignored_users:
                continue
            # if user_id == cross_user_id:
            #     continue
            test_dataset_path = test_dataset_path_template.format(cross_user_ids=cross_user_id)
            Testset = pd.read_csv(test_dataset_path, header=0)
            new_df = Testset.iloc[:, -16:]
            # 准备预测数据
            val = Testset.values
            val_X = val[:, :-16]
            num_features = val_X.shape[1]

            val_X = val_X.reshape(val_X.shape[0], 299, 10)

            # 使用加载的模型进行预测
            val_pred_angular = model_angle.predict(val_X)
            val_pred_linear = model_linear.predict(val_X)

            val_pred_angular = np.ravel(val_pred_angular)
            val_pred_linear = np.ravel(val_pred_linear)

            new_df['Predicted_linear'] = val_pred_linear
            new_df['Predicted_angular'] = val_pred_angular

            # 保存结果
            result_path = result_path_template.format(user_id=user_id, cross_user_ids=cross_user_id)
            new_df.to_csv(result_path, index=False)
            print(f'User {user_id} prediction completed and saved to {result_path}')

    except Exception as e:
            print(f'Error processing user {user_id}: {e}')

    print("All predictions completed.")

