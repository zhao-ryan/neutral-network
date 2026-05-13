# -*- coding: utf-8 -*-
"""
Created on Tue Feb 27 16:26:16 2024

@author: rzhao
"""


import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd



#%% 函数

def initialize_model(layers, random_seed=None):
    """
    初始化模型的权重和偏置。
    :param layers: 包括输入层、隐藏层和输出层节点数的列表
    :param random_seed: 随机种子
    :return: 包含模型参数和计算函数的字典
    """
    np.random.seed(random_seed)
    def relu(x):
        return np.maximum(0, x)
    hidden_layers = layers[:-1]
    model = {'weights': [], 'activations': []}
    
    for i in range(len(hidden_layers)-1):
        weight = np.random.uniform(-1,1,(hidden_layers[i], hidden_layers[i+1]))
        bias = np.random.uniform(-1,1,hidden_layers[i+1])
        # weight = np.random.randn(hidden_layers[i], hidden_layers[i+1])
        # bias = np.random.randn(hidden_layers[i+1])
        model['weights'].append((weight,bias))
        model['activations'].append(relu)  # 使用ReLU作为激活函数
    
    # 输出层不使用激活函数
    output_weight = np.random.uniform(-1,1,(hidden_layers[-1], layers[-1]))
    output_bias = np.random.uniform(-1,1,layers[-1])
    # output_weight = np.random.randn(hidden_layers[-1], layers[-1])
    # output_bias = np.random.randn(layers[-1])
    model['weights'].append((output_weight,output_bias))
    
    def model_function(X, show=False):
        layer_input = X
        for weights, activation in zip(model['weights'], model['activations']):
            weight, bias = weights
            layer_output = np.dot(layer_input, weight) + bias
            layer_input = activation(layer_output)
            if show:
                print(layer_output, layer_input)

        # 输出层计算
        final_output = np.dot(layer_input, model['weights'][-1][0]) + model['weights'][-1][1]
        if show:
            print(final_output)
        return final_output
    
    model['function'] = model_function
    return model

def generate_outputs(model_function, samples, input_dim, input_distribution='uniform', input_scale=1, input_move=0, noise_std=0.5, random_seed=None):
    """
    生成输入X，并根据模型和输入X计算输出Y。
    :param model: 函数模型
    :param samples: 要生成的样本数量
    :param input_dim: 输入数据的维度
    :param noise_std: 输出数据的噪声标准差
    :param random_seed: 随机种子
    :return: 输入数据X和模型输出Y
    """
    np.random.seed(random_seed)
    if input_distribution=='uniform':
        X = np.random.uniform(-5,5,(samples,input_dim)) * input_scale + input_move
    if input_distribution=='norm':
        X = np.random.randn(samples, input_dim) * input_scale + input_move
    y_true = model_function(X)
    y = y_true + np.random.randn(*y_true.shape) * noise_std
    return X, y


def plot_all_variables_relationship(model_function, X):
    # 计算所有变量的均值
    x_means = np.mean(X, axis=0)
    n_variables = X.shape[1]  # 获取自变量的数量
    
    for variable_index in range(n_variables):
        # 确定要变化的自变量的范围
        x_min, x_max = np.min(X[:, variable_index]), np.max(X[:, variable_index])
        x_values = np.linspace(x_min, x_max, 100)
        
        # 初始化一个空列表来存储预测值
        y_preds = []
        
        # 对于要变化的自变量的每个值，保持其他变量为它们的均值
        for x in x_values:
            x_input = x_means.copy()
            x_input[variable_index] = x
            y_pred = model_function(x_input.reshape(1, -1))
            y_preds.append(y_pred[0, 0])
        
        # 绘制变量与预测y之间的关系曲线
        plt.figure(figsize=(8, 6))
        plt.plot(x_values, y_preds, label=f'Variable {variable_index + 1} effect')
        plt.xlabel(f'Variable {variable_index + 1}')
        plt.ylabel('Predicted y')
        plt.title(f'Relationship between Variable {variable_index + 1} and Predicted y')
        plt.legend()
        plt.show()

def plot_interaction_effects(model_function, X):
    n = X.shape[1]  # 变量的数量
    fixed_values = np.median(X, axis=0)  # 使用中位数作为其他维度的固定值

    for dim1 in range(n):
        for dim2 in range(dim1 + 1, n):
            # 生成网格数据
            x = np.linspace(np.min(X[:, dim1]), np.max(X[:, dim1]), 100)
            y = np.linspace(np.min(X[:, dim2]), np.max(X[:, dim2]), 100)
            X_grid, Y_grid = np.meshgrid(x, y)
            Z = np.zeros_like(X_grid)

            # 计算网格上的函数值
            for i in range(X_grid.shape[0]):
                for j in range(X_grid.shape[1]):
                    temp_X = fixed_values.copy()
                    temp_X[dim1] = X_grid[i, j]
                    temp_X[dim2] = Y_grid[i, j]
                    Z[i, j] = model_function(temp_X.reshape(1, -1))

            # 绘图
            plt.figure(figsize=(8, 6))
            cp = plt.contourf(X_grid, Y_grid, Z, levels=np.linspace(Z.min(), Z.max(), 100), cmap='viridis')
            plt.colorbar(cp)
            plt.xlabel(f'Virable {dim1+1}')
            plt.ylabel(f'Virable {dim2+1}')
            plt.title(f'Interaction between Virable {dim1+1} and {dim2+1}')
            plt.show()




#%%

layers = [1,1] # linear
layers = [1,1,1] # call/put option
layers = [1,1,1,1] # only z shape, and no more if add more ones
layers = [1,2,1] # free two non-linear
layers = [1,2,2,1] # random wierd shapes

layers = [2,1] # multi-dimentional
layers = [2,4,2,1] # non-linear, unsure about interaction, need heat map


random_seed = None
model_true = initialize_model(layers, random_seed=random_seed)
model_function = model_true['function']

if 0: # show calculation process
    model_function(10, show=1)
    model_function(0, show=1)
    model_function(1, show=1)
    model_function(0.095, show=1)

#%%
samples = 1000
random_seed = 0
input_scale = 1
input_move = 0
noise_std=0
input_dim = layers[0]
X,y = generate_outputs(model_function, samples, input_dim, input_scale=input_scale, input_move=input_move, noise_std=noise_std, random_seed=random_seed)

plot_all_variables_relationship(model_function, X)
plot_interaction_effects(model_function, X)


#%%


# 假设的输入X





#%% old functions
'''
# 生成随机输入数据
def my_first_generation():
    X = np.random.randn(1000, 4)
    # 定义隐藏层权重和偏置
    weights_hidden = np.random.randn(4, 2)
    bias_hidden = np.random.randn(2)
    
    # 定义输出层权重和偏置
    weights_output = np.random.randn(2, 1)
    bias_output = np.random.randn(1)
    
    # 通过隐藏层传播输入
    hidden_layer = np.dot(X, weights_hidden) + bias_hidden
    hidden_layer_activation = np.maximum(0, hidden_layer)  # ReLU激活函数
    
    # 生成输出数据
    y_true = np.dot(hidden_layer_activation, weights_output) + bias_output
    
    # 加入随机扰动
    y = y_true + np.random.randn(*y_true.shape) * 0.5  # 增加一些噪声
    return X, y

# X, y = my_first_generation()
def generate_data(samples, layers, noise_std=0.5, random_seed=None):
    """
    生成随机数据，允许在函数内部临时设置随机种子。
    :param samples: 样本数量
    :param hidden_layers: 一个列表，其中包含每个隐藏层的节点数
    :param output_features: 输出层的节点数
    :param noise_std: 噪声标准差，默认为0.5
    :param random_seed: 随机种子，默认为None，不设置随机种子
    :return: 输入数据X和输出数据y
    """
    # 保存当前随机状态
    state = np.random.get_state()
    # 如果提供了随机种子，设置随机种子
    if random_seed is not None:
        np.random.seed(random_seed)
    
    hidden_layers = layers.copy()
    input_dim = hidden_layers.pop(0)
    output_dim = hidden_layers.pop()
    
    X = np.random.randn(samples, input_dim)
    layer_input = X
    
    # 逐层构建网络
    for nodes in hidden_layers:
        weights = np.random.randn(layer_input.shape[1], nodes)
        bias = np.random.randn(nodes)
        layer_output = np.dot(layer_input, weights) + bias
        layer_input = np.maximum(0, layer_output) # 应用ReLU激活函数
    
    weights_output = np.random.randn(layer_input.shape[1], output_dim)
    bias_output = np.random.randn(output_dim)
    y_true = np.dot(layer_input, weights_output) + bias_output
    y = y_true + np.random.randn(*y_true.shape) * noise_std
    
    # 恢复之前保存的随机状态
    np.random.set_state(state)
    
    return X, y
'''