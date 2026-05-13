# -*- coding: utf-8 -*-
"""
Created on Sun Feb 25 15:47:46 2024

@author: rzhao
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import pandas as pd
import sys
sys.path.append(r'L:\research toolbox')
import research_tool as tl
import ml_tool as ml

# 设置随机种子以确保结果可复现
np.random.seed(42)

# 生成特征数据
cov_matrix = np.array([[1, 0.1, 0.2], [0.1, 1, 0.3], [0.2, 0.3, 1]])
dim=len(cov_matrix)
n=1000
X = ml.generate_X_from_cov(cov_matrix, n, random_seed=None)

# 生成目标变量的权重

true_model = ml.generate_random_model([3,1], random_seed=None)
model_function = true_model['function']
weights = true_model['weights'][0][0]
bias = true_model['weights'][0][1]

#%%
y = ml.generate_random_y_from_X(model_function, X, noise_std=10, random_seed=None)


#%%
import random
#random.seed(42)
#tf.random.set_seed(42)

# 定义/重置模型
model = models.Sequential([
    layers.Dense(1)
])
# 编译模型
model.compile(optimizer='Adam', loss='mse')
# 训练模型
history = model.fit(X, y, batch_size=len(X), epochs=3000, verbose=0)
ml.plot_loss(history)
# 画图
y_pred = model.predict(X)
ml.plot_fitness(y_pred, y, title=None)
# 假设 model 是你的训练模型
weights_h, bias_h = model.layers[0].get_weights()



# OLS regression
para = tl.multi_regression(y, X, add_ones=True, Lasso_alpha=False, wls_weights=None, t_stats=False)
y_pred = X.dot(para[1:])+para[0]
ml.plot_fitness(y_pred, y, title='OLS fit')

# 创建一个 DataFrame 来比较原始和学习到的权重和偏置
comparison_df = pd.DataFrame({
    "Original Weights": weights.flatten(),  # 原始权重
    "Learned Weights": weights_h.flatten(),     # 学到的权重
    "OLS Weights": para[1:]
})

# 添加偏置比较
comparison_df.loc["Bias", "Original Weights"] = bias[0]
comparison_df.loc["Bias", "Learned Weights"] = bias_h[0]
comparison_df.loc["Bias", "OLS Weights"] = para[0]


tl.plot_bar(comparison_df)






