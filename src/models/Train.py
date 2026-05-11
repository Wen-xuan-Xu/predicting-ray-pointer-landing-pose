#%%
import datetime
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model
from math import sqrt
from numpy import concatenate
from matplotlib import pyplot
from keras.layers import Conv1D
from keras.layers import Masking
from keras.layers import MaxPooling1D
from keras.layers import Dropout
from tensorflow.keras.utils import to_categorical
from keras.models import load_model
from keras.callbacks import EarlyStopping, ModelCheckpoint
import h5py
import numpy as np
import pandas as pd
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Attention
from tensorflow.keras.callbacks import TensorBoard


train_path = f'D:\\NN\\Data\\\Study2Evaluation\\Dataset\\79_traindataset.csv'
test_path = f'D:\\NN\\Data\\\Study2Evaluation\\Dataset\\79_testdataset.csv'

Trainset = pd.read_csv(train_path,header=0)
Testset = pd.read_csv(test_path,header=0)

train=Trainset
val=Testset

train=train.values
val=val.values

train_X = train[:, :-16]  # 去掉最后15列
num_features = train_X.shape[1]  # 总特征列数

train_y = train[:, -9]

val_X = val[:, :-16]
val_y = val[:, -9]


#%%
train_X = train_X.reshape(train_X.shape[0],299,10)
val_X = val_X.reshape(val_X.shape[0],299,10)
log_dir = os.path.join("logs", "fitEvaluation",f"user79_Evaluation_Linear")
tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)

#%%
keras_callbacks = ModelCheckpoint(
    filepath=f'model/Evaluation/Angular/79_best_mode_lLinear.h5',  # 模型保存的文件路径
    save_best_only=True,  # 只保存在验证集上性能最好的模型
    monitor='val_loss',  # 监控的指标是验证集上的损失
    mode='min',  # 监控的指标是“最小化”
    verbose=1  # 打印保存模型的日志
)

input_shape = None, train_X.shape[2]

model = Sequential([
    Masking(mask_value=-10., input_shape=input_shape),
    # 接下来是您的LSTM层
    LSTM(128, return_sequences=True),
    # 第二层LSTM
    LSTM(64, return_sequences=True),
    # 第三层LSTM
    LSTM(32,return_sequences=True),
    LSTM(16),
    Dropout(0.4),
    # 全连接层
    Dense(32, activation='sigmoid'),
    Dropout(0.2),
    # 输出层
    Dense(1, activation='linear')
])

optimizer = Adam(learning_rate=0.001)
# # 编译模型
model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
# # 打印模型结构
model.summary()
history = model.fit(train_X, train_y, epochs=30, batch_size=32, validation_data=(val_X, val_y), verbose=2, shuffle=True, callbacks=[keras_callbacks,tensorboard_callback])

