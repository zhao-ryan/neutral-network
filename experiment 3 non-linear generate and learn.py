# -*- coding: utf-8 -*-
"""
Created on Sun Feb 25 17:20:34 2024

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


def earlystop_simple(patience=10, verbose=0):
    early_stop_callback = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',  # 监测的指标
        patience=10,         # 指标在10个epochs内没有改进则停止训练
        verbose=0,           # 打印早停信息
        mode='min',          # 监测指标的目标是最小化
        restore_best_weights=True,  # 恢复到最佳模型的权重
    )
    return early_stop_callback

def model_build(layers, optimizer='adam', loss='mse'):
    model = tf.keras.Sequential()
    hidden_layers = layers.copy()
    input_dim = hidden_layers.pop(0)
    output_dim = hidden_layers.pop()
    for i, units in enumerate(hidden_layers):
            model.add(tf.keras.layers.Dense(units, activation='relu'))
    model.add(tf.keras.layers.Dense(output_dim))
    model.compile(optimizer=optimizer, loss=loss)
    '''
    # 第一层需要指定input_shape
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(2, activation='relu', input_shape=(input_dim,)),
        tf.keras.layers.Dense(1)
    ])
    '''
    return model


def plot_loss(history):
    
    df_loss = pd.DataFrame(history.history)
    df_loss.plot()
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.show()


def plot_fitness(y_pred, y, title=None):
    
    plt.scatter(y, y_pred, alpha=0.5)
    if not title:
        plt.title('Predicted vs Actual Values')
    else:
        plt.title(title)
    plt.xlabel('Actual values')
    plt.ylabel('Predicted values')
    
    # 绘制 y = x 的参考线，以便于观察预测值是否接近真实值
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
    plt.show()


def multi_initial_training(model_test_run, n_iterations=10, plt_close=0):
    best_loss = np.inf
    best_model = None
    best_history = None
    n_iterations = n_iterations  # 训练模型的次数
    loss_hist=[]
    for i in range(n_iterations):
        model, loss, history = model_test_run()
        print(f"Iteration {i+1}, Loss: {loss}")
        if loss < best_loss:
            best_loss = loss
            best_model = model
            best_history = history
            print(f"New best model found at iteration {i+1}")
        loss_hist.append(np.log(loss))
    model = best_model
    print(f"Training completed. Best Loss: {best_loss}")
    if not plt_close:
        plt.scatter(range(len(loss_hist)), loss_hist)
        plt.title("Loss Histogram")
    return model, best_history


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




#%% imaginary model
layers = [4,2,1]
random_seed = 42
model_true = initialize_model(layers, random_seed=random_seed)
model_function = model_true['function']

if 0: # show calculation process
    model_function(10, show=1)


#%% random sampling from the model
samples = 3000
random_seed = 0
input_scale = 1
input_move = 0
noise_std=1
input_dim = layers[0]
X,y = generate_outputs(model_function, samples, input_dim, input_scale=input_scale, input_move=input_move, noise_std=noise_std, random_seed=random_seed)
y_real = model_function(X)
plot_fitness(y, y_real)
# look at the shape
plot_all_variables_relationship(model_function, X)

X_test,y_test = generate_outputs(model_function, 100, input_dim, input_scale=input_scale, input_move=input_move, noise_std=noise_std, random_seed=random_seed)
plot_fitness(y_test, model_function(X_test))


#%% train the model
if 0:
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(2, activation='relu', input_shape=(layers[0],)),
        tf.keras.layers.Dense(1)
    ])
    model.compile(optimizer='SGD', loss='mse')


model = model_build(layers, optimizer='SGD', loss='mse')


earlystop_callbacks = earlystop_simple(patience=20)
history = model.fit(X, y,
                    batch_size=None,
                    epochs=100,
                    verbose=0,
                    callbacks=earlystop_callbacks,
                    validation_split=0.1,
                    validation_data=None,
                    shuffle=True)

plot_loss(history)
plot_fitness(model.predict(X), y, 'In-sample')
plot_fitness(model.predict(X_test), y_test, 'Out-sample')

loss = model.evaluate(X, y, verbose=0)


#%% multi_initiation
def model_test_run():
    if 0:
        earlystop_callbacks = earlystop_simple(patience=10)
    model = model_build(layers, optimizer='SGD', loss='mse')
    history = model.fit(X, y,
                        batch_size=None,
                        epochs=100,
                        verbose=0,
                        callbacks=None,
                        validation_split=0.1,
                        validation_data=None,
                        shuffle=True)
    loss = model.evaluate(X, y, verbose=0)
    return model, loss, history


model, history = multi_initial_training(model_test_run, n_iterations=10)
plot_loss(history)
plot_fitness(model.predict(X), y, 'In-sample')
plot_fitness(model.predict(X_test), y_test, 'Out-sample')
# 使用最佳模型进行预测和评估...


#%%


# 假设 best_model 是我们的训练好的模型，X 是输入数据集

# 对模型中的所有自变量进行分析

plot_all_variables_relationship(lambda x: model.predict(x, verbose=0), X)
plot_interaction_effects(model_function, X)

if 0:
    plot_all_variables_relationship(model_function, X)

model.trainable_weights
model_true['weights']







