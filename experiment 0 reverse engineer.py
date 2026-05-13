# -*- coding: utf-8 -*-
"""
Created on Wed Jun 28 14:38:57 2023

@author: rzhao
"""

import pandas as pd
import sys
sys.path.append('U:\\GROUPS\\MACRO\\Research\\RP_Equity\\MacroPy\\macropy_bt_research\\resources')
sys.path.append(r'L:\research toolbox')
import research_tool as tl
import matplotlib.pyplot as plt
from pandas import ExcelWriter
import numpy as np
sys.path.append('U:\\GROUPS\\MACRO\\Prod\\RPEQ\\source\\macro_prod_rp\\')
import utils.equity_data as ed


#%% import tensorflow
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import random
# Load your dataset into a pandas DataFrame


#%% load data
universe = 'SP500'
Stocks_org = tl.load_everything(universe=universe)

#%% processing and check
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

Stocks_data = Stocks_org.copy() #tl.query(Stocks_org, t=(199912, 202312))

factor_mapping={'qual_nm_terd':'Q','value_bpf_ep_ep12':'V','momb_12x1':'M','ivol':'L','size':'S','cw_beta':'B'}
for key, value in factor_mapping.items():
    #Stocks_data[value] = Stocks_data[key]
    #Stocks_data[value] = tl.score_standardize(Stocks_data, key)
    Stocks_data[value] = tl.score_to_rank(Stocks_data, key, scale_type='score')

factor_list = ['Q', 'V', 'M', 'L', 'S', 'B']
factor_list = ['Q', 'V', 'M', 'L', 'B']
factor_list = ['Q', 'V', 'M']

# # fact sect
# factors_factset, factors_factset_dict = tl.load_factset(universe, data_lag='default')
# # barra factors
# Factors_raw = ed.load_all_factor_scores(universe)
# barra_list = [i for i in Factors_raw.columns if i.startswith('blt')]
# Factors_barra = Factors_raw[tl.ids+barra_list]
if 0:
    tl.stock_data_check(Stocks_data, factor_list)


#%% train_test split
Stocks = tl.query(Stocks_data, t=(199412, 202312)) #Stocks[Stocks_trial.monthid==202212]
x_labels = factor_list
y_label_name = 'return_x_rf'
y_label = 'premium'

#Stocks_trial['premium'] = tl.score_to_rank(Stocks_trial, y_label_name, scale_type='score')
Stocks[y_label] = tl.score_standardize(Stocks, y_label_name)

monthid_list = Stocks.monthid.unique()
split_point = monthid_list.tolist().index(201412)
monthids_train = monthid_list[:split_point]
monthids_test = monthid_list[split_point:]
Stocks_train = Stocks[Stocks.monthid.isin(monthids_train)]
Stocks_test = Stocks[Stocks.monthid.isin(monthids_test)]
X_train = Stocks_train[x_labels]
y_train = Stocks_train[y_label]
X_test = Stocks_test[x_labels]
y_test = Stocks_test[y_label]

# X = Stocks[Stocks.monthid<][['Q', 'M', 'B']]
# y = Stocks['B40_QM30'].astype(int)

#%% training model

def batch_generator(Stocks):
    grouped = Stocks.groupby('monthid')
    while True:  # Loop forever so the generator never terminates
        for name, group in grouped:
            pass
            X_batch = group[x_labels]
            y_batch = group[[y_label]]
            yield X_batch, y_batch

# Define the neural network model
model = Sequential()
#model.add(Dense(2, activation='relu', input_shape=(X_train.shape[1],)))
#model.add(Dense(2, activation='relu'))
model.add(Dense(1))
# model.add(Dense(2, activation='sigmoid'))
# model.add(Dense(1, activation='sigmoid'))  # Output layer with sigmoid activation for binary classification
# Compile the model
if 0:
    model.compile(loss='binary_crossentropy', optimizer='adam',
                  metrics=['accuracy',
                           tf.keras.metrics.Precision(), 
                           tf.keras.metrics.Recall(), 
                           #tf.keras.metrics.AUC()
                           ])
if 1:
    model.compile(optimizer='SGD', loss='mse')

if 0:
    # Train with the generators
    model.fit(batch_generator(Stocks_train), 
              steps_per_epoch=len(Stocks_train['monthid'].unique()), 
              epochs=20, 
              validation_data=batch_generator(Stocks_test), 
              validation_steps=len(Stocks_test['monthid'].unique()))

if 0:
    # Train the model
    model.fit_generator(batch_generator(Stocks_train), 
                        steps_per_epoch=len(Stocks_train['monthid'].unique()), 
                        epochs=50)

if 0:
    # Train the model
    model.fit(X_train, y_train, epochs=50, batch_size=len(X_train)/5, validation_data=(X_test, y_test))
if 1:
    model.fit(X_train, y_train, epochs=100, batch_size=len(X_train), validation_split=0)

if 1:
    model.evaluate(X_test, y_test)

# Evaluate the model on the test set
# loss, accuracy, Precision, Recall = model.evaluate(X_test, y_test)
# print('Accuracy: %.2f' % (accuracy*100))
# predictions = model.predict(X)
# Stocks['Model_prob'] = predictions.flatten()
# Stocks['Model_predict'] = (predictions > 0.5).astype(int).flatten()

#%% Q, V, M standalone
quantiles=5

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
stats1, _, _ = tl.return_performance_relative(data_result, title='just Q', method='arithmetic', ylim=[-10,305])

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'V', factor_name_abbr=None, quantiles=quantiles, weight='ew')
stats2, _, _ = tl.return_performance_relative(data_result, title='just V', method='arithmetic', ylim=[-10,305])

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'M', factor_name_abbr=None, quantiles=quantiles, weight='ew')
stats3, _, _ = tl.return_performance_relative(data_result, title='just M', method='arithmetic', ylim=[-10,305])



#%%
para = tl.multi_regression(y_train, X_train, add_ones=True, Lasso_alpha=False, wls_weights=None, t_stats=False)
Stocks_train['alpha_ols'] = X_train.dot(para[1:])

quantiles=3

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='just Q', method='arithmetic')

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'alpha_ols', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='model', method='arithmetic')


Stocks_train[[y_label,'alpha_ols']].corr()

Stocks_train[[y_label,'Q']].corr()




#%% result in sample
Stocks_train['alpha'] = model.predict(X_train)
xxx = Stocks_train[Stocks_train.monthid==202312]

quantiles=5

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='just Q', method='arithmetic')

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'alpha', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='model', method='arithmetic')

print(model.trainable_weights)


#%% result
Stocks_test['alpha'] = model.predict(X_test)
xxx = Stocks_test[Stocks_test.monthid==202312]

quantiles=[0,0.2,0.8,1]

data_result, _ = tl.to_return_factor_quintile(Stocks_test, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance(data_result, title='just Q')

data_result, _ = tl.to_return_factor_quintile(Stocks_test, 'alpha', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance(data_result, title='model')





