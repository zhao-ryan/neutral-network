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
Stocks_org = tl.load_everything(universe=universe,current_constituents_01=0)

#%% process
Stocks_data = Stocks_org.copy()
return_pivot = Stocks_data.pivot(index='monthid', columns='stock_id', values='tret_usd')
return_pivot_3m = tl.shift_monthid(return_pivot.rolling(window=3).mean(), -3)
return_pivot_12m = tl.shift_monthid(return_pivot.rolling(window=12).mean(), -12)
std_pivot_12m = tl.shift_monthid(return_pivot.rolling(window=12).std(), -12)

def melt_pivot(df, value_name, id_vars='monthid', var_name='stock_id'):
    return df.reset_index().melt(id_vars=id_vars, var_name=var_name, value_name=value_name).dropna()
        
return_pivot_3m = melt_pivot(return_pivot_3m, 'return_f3')
return_pivot_12m = melt_pivot(return_pivot_12m, 'return_f12')
std_pivot_12m = melt_pivot(std_pivot_12m, 'std_f3')

Stocks_data = Stocks_data.merge(return_pivot_3m, on=tl.ids, how='left')
Stocks_data = Stocks_data.merge(return_pivot_12m, on=tl.ids, how='left')
Stocks_data = Stocks_data.merge(std_pivot_12m, on=tl.ids, how='left')


#%% processing and check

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

#%% target creation
risk_aversion = 0.5
# Stocks_data['premium'] = (Stocks_data['return_f12']/100 - risk_aversion*Stocks_data['std_f3']**2/10000)*100
# Stocks_data['premium'] = Stocks_data['return_f3']

Stocks_data['premium'] = (Stocks_data['return_f12']*0.8+Stocks_data['return_f3']*0.2) - risk_aversion*Stocks_data['std_f3']**2/100



#%% train_test split
Stocks = tl.query(Stocks_data, t=(199412, 202312)) #Stocks[Stocks_trial.monthid==202212]
x_labels = factor_list
y_label_name = 'premium'
y_label = 'premium'

#Stocks[y_label] = tl.score_standardize(Stocks, y_label_name)
Stocks[y_label] = tl.score_to_rank(Stocks, y_label_name, scale_type='score')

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
model.add(Dense(1))
model.compile(optimizer='Adam', loss='mse')

history = model.fit(X_train, y_train,
                    batch_size=len(X_train),
                    epochs=3000,
                    verbose=0,
                    callbacks=None,
                    validation_split=0,
                    validation_data=None,
                    shuffle=False)
ml.plot_loss(history)
model.trainable_weights
Stocks_train['alpha'] = model.predict(X_train)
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
quantiles=3

data_result, _ = tl.to_return_factor_quintile(Stocks_test, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='just Q', method='arithmetic')
tl.return_performance(data_result, title='just Q')

data_result, _ = tl.to_return_factor_quintile(Stocks_test, 'alpha', factor_name_abbr=None, quantiles=quantiles, weight='ew')
tl.return_performance_relative(data_result, title='model', method='arithmetic')
tl.return_performance(data_result, title='model')

