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

import ml_tool as ml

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

#Stocks[y_label] = tl.score_standardize(Stocks, y_label_name)
y_label_ = y_label
categories = 3
Stocks[y_label_] = tl.score_to_rank(Stocks, y_label_name, scale_type='rank_pct')
Stocks[y_label_] = Stocks.groupby('monthid')[y_label_name].transform(lambda x: pd.qcut(x, categories, labels=False))
y_label = [y_label_+'%d' %(d+1) for d in range(categories)]
Stocks[y_label] = pd.get_dummies(Stocks[y_label_]).astype(int)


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

#%% Q, V, M standalone
quantiles=5

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
stats1, _, _ = tl.return_performance_relative(data_result, title='just Q', method='arithmetic', ylim=[-10,305])

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'V', factor_name_abbr=None, quantiles=quantiles, weight='ew')
stats2, _, _ = tl.return_performance_relative(data_result, title='just V', method='arithmetic', ylim=[-10,305])

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'M', factor_name_abbr=None, quantiles=quantiles, weight='ew')
stats3, _, _ = tl.return_performance_relative(data_result, title='just M', method='arithmetic', ylim=[-10,305])


#%% training and prediction

# Define the neural network model
model = Sequential()
model.add(Dense(3, activation='softmax'))
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy',
                tf.keras.metrics.Precision(), 
                tf.keras.metrics.Recall()] )
#class_weight = {0: 1,  # 多数类的权重
#                1: 4}  # 少数类的权重，比多数类高
history = model.fit(X_train, y_train,
 #                   class_weight=class_weight,
                    batch_size=len(X_train),
                    epochs=3000,
                    verbose=0,
                    callbacks=None,
                    validation_split=0,
                    validation_data=None,
                    shuffle=False)
ml.plot_loss(history)
model.trainable_weights

#%%
Stocks_train[['prob_%d' %(d+1) for d in range(categories)]] = model.predict(X_train)
Stocks_train['predicted_category'] = np.argmax(Stocks_train[['prob_%d' %(d+1) for d in range(categories)]], axis=1)+1

Stocks_train['alpha'].hist()

Stocks_test['alpha'] = model.predict(X_test)

#%% train and prediction of OLS
para = tl.multi_regression(y_train, X_train, add_ones=True, Lasso_alpha=False, wls_weights=None, t_stats=False)
Stocks_train['alpha_ols'] = X_train.dot(para[1:])
Stocks_test['alpha_ols'] = model.predict(X_test)

#%%

Stocks_train[[y_label,'alpha']].corr()
Stocks_train[[y_label,'alpha_ols']].corr()
Stocks_train[[y_label,'Q']].corr()

Stocks_test[[y_label,'alpha']].corr()
Stocks_test[[y_label,'alpha_ols']].corr()
Stocks_test[[y_label,'Q']].corr()


#%%
ml.plot_fitness(Stocks_train['alpha'], y_train, 'In-sample')
ml.plot_fitness(Stocks_test['alpha'], y_test, 'Out-sample')

#%%


loss = model.evaluate(X_train, y_train, verbose=0)
model_function = lambda x: model.predict(x, verbose=0)
ml.plot_all_variables_relationship(model_function, np.array(X_train))
ml.plot_interaction_effects(model_function, np.array(X_train))



#%% in-sample performance (OLS)

quantiles=3

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='just Q', method='arithmetic')

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'alpha_ols', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='model', method='arithmetic')



#%% in-sample performance

quantiles=3

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='just Q', method='arithmetic')

data_result, _ = tl.to_return_factor_quintile(Stocks_train, 'alpha', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='model', method='arithmetic')

print(model.trainable_weights)


#%% test/out sample performance
xxx = Stocks_test[Stocks_test.monthid==202312]

quantiles=[0,0.2,0.8,1]

data_result, _ = tl.to_return_factor_quintile(Stocks_test, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='just Q', method='arithmetic')

data_result, _ = tl.to_return_factor_quintile(Stocks_test, 'alpha', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='model', method='arithmetic')





