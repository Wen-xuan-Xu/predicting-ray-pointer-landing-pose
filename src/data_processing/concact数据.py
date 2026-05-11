import pandas as pd

# Define user IDs and ignored users

user_ids = {75,79}

# Define the dataset path templates
train_dataset_path_template = '../Data/Study2Evaluation/preprocessed/cleaned/{user_id}_train_data_preprocessed_evaluation.csv'
test_dataset_path_template = '../Data/Study2Evaluation/preprocessed/cleaned/{user_id}_test_data_preprocessed_evaluation.csv'

# Initialize empty lists to store DataFrames

dataframes=[]

# Loop through each user ID
for user_id in user_ids:
    # Construct file paths
    train_file_path = train_dataset_path_template.format(user_id=user_id)
    test_file_path = test_dataset_path_template.format(user_id=user_id)

    # Read and concatenate train datasets
    try:
        train_df = pd.read_csv(train_file_path)
        test_df = pd.read_csv(test_file_path)
        dataframes.append(train_df)
        dataframes.append(test_df)
    except FileNotFoundError as e:
        print(f"Train file not found for user {user_id}: {e}")

# Concatenate all train DataFrames into one large DataFrame
combined_train_df = pd.concat(dataframes, ignore_index=True)
# Optionally, you can save the combined DataFrames to new CSV files
combined_train_df.to_csv('../Data/Study2Evaluation/Dataset/combined_preprocessed_evaluation.csv', index=False)

print("Combined train and test datasets created successfully.")
