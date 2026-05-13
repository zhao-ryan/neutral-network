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
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Concatenate
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.regularizers import l1

import random
# Load your dataset into a pandas DataFrame


#%% load data
universe = 'SP500'
Stocks_org_ = tl.load_everything(universe=universe,current_constituents_01=0,factor_list='all')

#%% process future return
Stocks_org = Stocks_org_.copy()
if 1: # SP has duplicated
    Stocks_org = Stocks_org.drop_duplicates(subset=['monthid', 'stock_id'])
return_pivot = Stocks_org.pivot(index='monthid', columns='stock_id', values='tret_usd')
#return_pivot = return_pivot.apply(lambda row: row.fillna(row.mean()), axis=1)

def melt_pivot(df, value_name, id_vars='monthid', var_name='stock_id'):
    return df.reset_index().melt(id_vars=id_vars, var_name=var_name, value_name=value_name).dropna()

if 0:
    return_pivot_3m = tl.shift_monthid(tl.rolling_return(return_pivot, 3, method='geometric', calculation='mean'), -3)
    return_pivot_3m = melt_pivot(return_pivot_3m, 'return_f3')
    Stocks_org = Stocks_org.merge(return_pivot_3m, on=tl.ids, how='left')

return_pivot_6m = tl.shift_monthid(tl.rolling_return(return_pivot, 6, method='geometric', calculation='mean'), -6)
return_pivot_6m = melt_pivot(return_pivot_6m, 'return_f6')
Stocks_org = Stocks_org.merge(return_pivot_6m, on=tl.ids, how='left')

return_pivot_12m = tl.shift_monthid(tl.rolling_return(return_pivot, 12, method='geometric', calculation='mean'), -12)
return_pivot_12m = melt_pivot(return_pivot_12m, 'return_f12')
Stocks_org = Stocks_org.merge(return_pivot_12m, on=tl.ids, how='left')

if 0:
    std_pivot_12m = tl.shift_monthid(return_pivot.rolling(window=12).std(), -12)
    std_pivot_12m = melt_pivot(std_pivot_12m, 'std_f12')
    Stocks_org = Stocks_org.merge(std_pivot_12m, on=tl.ids, how='left')

if 0:
    beta_pivot = Stocks_org.pivot(index='monthid', columns='stock_id', values='cw_beta')
    beta_pivot_12m = tl.shift_monthid(beta_pivot.rolling(window=12).mean(), -12)
    beta_pivot_12m = melt_pivot(beta_pivot_12m, 'beta_f12')
    Stocks_org = Stocks_org.merge(beta_pivot_12m, on=tl.ids, how='left')

Stocks_org = Stocks_org[Stocks_org.current_constituent == 1] # keep only current universe names.

## mkt return
mkt_return = tl.portfolio_to_return(Stocks_org, 'cw')
if 0:
    mkt_return_12m = tl.shift_monthid(tl.rolling_return(mkt_return, 12, method='geometric', calculation='mean'), -12).reset_index().rename(columns={'cw':'mkt_f12'})
    Stocks_org = Stocks_org.merge(mkt_return_12m, on='monthid', how='left')

#%% predictor preperation. Score rank is fixed based on original universe
factor_list = ['Q', 'V', 'M', 'L', 'B', 'I', 'S']
factor_list = ['Q1', 'Q2', 'M', 'V', 'L', 'B', 'I', 'S']

def create_standard_score(Stocks_data):
    Stocks_data = Stocks_data.copy()
    factor_mapping={'qual_nm_terd':'Q','value_bpf_ep_ep12':'V','momb_12x1':'M','ivol':'L','size':'S','cw_beta':'B'}
    factor_mapping={'qual_nm_terd':'Q','momb_12x1':'M',
                    'ivol':'L','size':'S','cw_beta':'B', 'blt_invsqlty':'I',
                    'bp':'bp','ep':'ep',
                    'nm_quality_f': 'Q1', 'qualm_tdse_ev_roe_dy': 'Q2'}
    for key, value in factor_mapping.items():
        Stocks_data[value] = tl.score_to_rank(Stocks_data, key, scale_type='score')
    
    Stocks_data['V'] = Stocks_data['bp'] + Stocks_data['ep']
    Stocks_data['V'] = tl.score_to_rank(Stocks_data, 'V', scale_type='score')
    return Stocks_data

Stocks_data = create_standard_score(Stocks_org)

#%% target creation  #Only keep data with target premiums.

# Stocks_data['premium'] = (Stocks_data['return_f12']/100 - risk_aversion*Stocks_data['std_f12']**2/10000)*100
# Stocks_data['premium'] = Stocks_data['return_f3']

# return premium
if 0:
    risk_aversion = 0
    Stocks_data['premium'] = (Stocks_data['return_f12']*0.8+Stocks_data['return_f3']*0.2) - risk_aversion*Stocks_data['std_f12']**2/100
    # alpha premium
    Stocks_data['premium'] = (Stocks_data['return_f12']*0.8+Stocks_data['return_f3']*0.2) - Stocks_data['beta_f12']*Stocks_data['mkt_f12']
    # risk aversion premium
    risk_aversion = 0.5
    Stocks_data['premium'] = (Stocks_data['return_f12']*0.5+Stocks_data['return_f3']*0.5) - risk_aversion*Stocks_data['std_f12']**2/100
    Stocks_data['premium'] = Stocks_data['return_f12']
    Stocks_data['premium'] = Stocks_data['return_f6']
    Stocks_data['premium'] = Stocks_data['return_f3']

if 0:
    Stocks_data['return_f12'] = Stocks_data['return_f12'].fillna(Stocks_data['return_f6']*0.5 + Stocks_data.groupby('monthid')['return_f12'].transform(lambda x: x.mean())*0.5)
Stocks_data['premium'] = Stocks_data['return_f6']*0.2 + Stocks_data['return_f12']*0.8


stocks_data_ = Stocks_data[~Stocks_data['premium'].isna()] # data only with future returns.
stocks_data_['premium'] = tl.score_to_rank(stocks_data_, 'premium', scale_type='score',)

tl.plot_distribution(stocks_data_, 'premium')

Stocks_data[Stocks_data.monthid<=202212][['return_future','return_f6','return_f12','premium']].isna().sum()/len(Stocks_data[Stocks_data.monthid<=202212])


#%%

# Stocks_data_ = tl.query(Stocks_data, t=(199412, 202312))
# stocks_data_ = tl.query(stocks_data_, t=(199412, 202312))
Stocks_data_ = tl.query(Stocks_data, t=(199912, 202312))
stocks_data_ = tl.query(stocks_data_, t=(199912, 202312))
# # fact sect
# factors_factset, factors_factset_dict = tl.load_factset(universe, data_lag='default')
# # barra factors
# Factors_raw = ed.load_all_factor_scores(universe)
# barra_list = [i for i in Factors_raw.columns if i.startswith('blt')]
# Factors_barra = Factors_raw[tl.ids+barra_list]
if 0:
    tl.stock_data_check(stocks_data_, factor_list)


#%% train validation test split
stocks_data = stocks_data_.copy() #Stocks[Stocks_trial.monthid==202212]


train_end_monthid = 201412
if 0: #reduce dumplicated
    Stocks = stocks_data[stocks_data.monthid%100%3==0]  # Stocks is used to create train test data
else:
    Stocks = stocks_data.copy()
monthid_list = Stocks.monthid.unique()

x_labels = factor_list
y_label_name = 'premium'
y_label = 'premium'

#Stocks[y_label] = tl.score_standardize(Stocks, y_label_name)

#split_point = monthid_list.tolist().index(train_end_monthid)
monthids_train = [d for d in monthid_list if d<=train_end_monthid] #monthid_list[:split_point]
monthids_val = monthids_train[4::5] # validation every 5 months to break seasonality
monthids_train = list(set(monthids_train) - set(monthids_val))
monthids_train.sort()

monthids_test = [d for d in monthid_list if d>train_end_monthid] #monthid_list[split_point:]
Stocks_train = Stocks[Stocks.monthid.isin(monthids_train)]
Stocks_val = Stocks[Stocks.monthid.isin(monthids_val)]
Stocks_test = Stocks[Stocks.monthid.isin(monthids_test)]
X_train = Stocks_train[x_labels]
y_train = Stocks_train[y_label]
X_val = Stocks_val[x_labels]
y_val = Stocks_val[y_label]
X_test = Stocks_test[x_labels]
y_test = Stocks_test[y_label]

# data distribution
if 0:
    for F in factor_list:
        tl.plot_distribution(Stocks, F) # data with premium
if 1:
    for F in factor_list:
        tl.plot_distribution(Stocks_data_, F) # original
tl.plot_distribution(Stocks, 'premium')

# X = Stocks[Stocks.monthid<][['Q', 'M', 'B']]
# y = Stocks['B40_QM30'].astype(int)


#%% Q, V, M standalone
if 0:
    quantiles=3
    
    for F in factor_list:
        try:
            data_result, _ = tl.to_return_factor_quintile(stocks_data, F, factor_name_abbr=None, quantiles=quantiles, weight='ew')
            stats1, _, _ = tl.return_performance_relative(data_result, title='just '+F, method='arithmetic', ylim=[-10,305])
        except:
            data_result, _ = tl.to_return_factor_quintile(tl.query(stocks_data,(train_end_monthid,None)), F, factor_name_abbr=None, quantiles=quantiles, weight='ew')
            stats1, _, _ = tl.return_performance_relative(data_result, title='just '+F, method='arithmetic')
    

#%% packed build compile and train

# Define the neural network model
def model_build_compile_train():
    # No parameter, only packaging purpose
    model = Sequential()
    model.add(Dense(9, activation='relu', kernel_regularizer=l1(0.005)))
    model.add(BatchNormalization())
    model.add(Dense(6, activation='relu', kernel_regularizer=l1(0.005)))
    model.add(BatchNormalization())
    model.add(Dense(3, activation='relu', kernel_regularizer=l1(0.005)))
    model.add(BatchNormalization())
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')

    earlystop_callbacks = ml.earlystop_simple(patience=20) # None
    history = model.fit(X_train, y_train,
                        batch_size=500,
                        epochs=500,
                        verbose=0,
                        callbacks=earlystop_callbacks,
                        validation_split=None,
                        validation_data=(X_val, y_val),
                        shuffle=True)
    #loss = model.evaluate(X_train, y_train, verbose=0)

    ml.plot_loss(history, ylim=[0,None])
    #model.trainable_weights
    return model, history



def single_run(i):
    while 1:
        print('----- ', i, 'run -----')
        model, history = model_build_compile_train()
        ## prediction is made to full data
        Stocks_data_[f'alpha{i}'] = model.predict(Stocks_data_[x_labels])
        tl.plot_distribution(Stocks_data_, f'alpha{i}')
        # convert alpha to monthly rank
        if ml.check_data_spead_out(Stocks_data_, f'alpha{i}', quntiles=5, threshold = 0.3): # need to use original distribution to check
            print('distribution valid')
            try:
                Stocks_data_[f'alpha{i}r'] = tl.score_to_rank(Stocks_data_, f'alpha{i}', scale_type='score')
                Stocks_data_train = Stocks_data_[Stocks_data_.monthid<=train_end_monthid]
                Stocks_data_test = Stocks_data_[Stocks_data_.monthid>train_end_monthid]
                data_result, _ = tl.to_return_factor_quintile(Stocks_data_train, f'alpha{i}', quantiles=quantiles, weight='ew')
                tl.return_performance(data_result, title=f'model_{i} In-Sample')
                plt.show()  # 显示当前图表
                spread_df.loc[i,'spread'] = tl.ret_geomean(data_result).diff(quantiles-1)[-1]
                data_result, _ = tl.to_return_factor_quintile(Stocks_data_test, f'alpha{i}', quantiles=quantiles, weight='ew')
                tl.return_performance(data_result, title=f'model_{i} Out-of-Sample')
                plt.show()  # 显示当前图表
                spread_df.loc[i,'spread_out'] = tl.ret_geomean(data_result).diff(quantiles-1)[-1]
                models[i-1]=model
                histories[i-1]=pd.DataFrame(history.history)
                losses[i-1]=pd.DataFrame(history.history).iloc[-1]
                
            except:
                print('something went wrong here')
            break
        else:
            print('distribution not valid')

            
#%% multi-train new
num_run = 10
models = [None]*num_run
histories = [None]*num_run
losses = [None]*num_run
spread_df = pd.DataFrame(index=range(1, num_run+1))
quantiles=3
for i in range(1, num_run+1):
    single_run(i)

assmble_list = spread_df.spread.nlargest(5).index


#%% plot spread distribution (old: find unvalid spead)
if 0:
    if spread_df.std() / spread_df.mean() >0.1:
        screen_line = spread_df.mean() - 0.25*spread_df.std()
        screen_list = spread_df.index[spread_df < screen_line].tolist()
        spread_df.plot(kind='bar',title='Screen Out: '+str(screen_list))
        plt.axhline(y=spread_df.mean(), color='g')
        plt.axhline(y=screen_line, color='r', linestyle='--')

if spread_df.spread.std() / spread_df.spread.mean() >0.1:
    print('std too more than 10%')

std_line = spread_df.spread.mean() - spread_df.spread.std()
spread_df['spread_out_'] = spread_df['spread_out'] - spread_df['spread_out'].mean()+spread_df['spread'].mean()
spread_io_corr = spread_df[['spread','spread_out']].corr(method='spearman').iloc[0,1]
spread_df[['spread','spread_out_']].plot(kind='bar',title=f'Multi-train stats: std/mean: {spread_df.spread.std()/spread_df.spread.mean():.2f}, corr: {spread_io_corr:.2f}')
plt.axhline(y=spread_df.spread.mean(), color='g')
plt.axhline(y=std_line, color='r', linestyle='--')

if spread_io_corr<0.3:
    assmble_list = list(range(1,11))

#%% make sure in-sample out-sample same order

print(spread_df.spread.nlargest(num_run).index.tolist())
print(spread_df.spread_out.nlargest(num_run).index.tolist())

### consider retrain unvalid spread
# for i in screen_list:
#     single_run(i)

#%% check correlation
#corr = Stocks_data_[[f'alpha{i}r' for i in range(1, num_run+1)]].corr()
corr = Stocks_data_[[f'alpha{i}r' for i in assmble_list]].corr()
corr_series = corr.stack()
corr_series_ = corr_series[corr_series!=1]
corr_series.plot(style='o', title=f'Ensemble. Mean: {corr_series_.mean():.2f}, Min: {corr_series_.min():.2f}')


tl.plot_pca_of_correlation_matrix(corr, corr.columns)
tl.plot_pca_3d_of_correlation_matrix(corr, corr.columns)


#%% assemble top models if in-out sample performance seems perserve
Stocks_data_['alpha_nn'] = Stocks_data_[[f'alpha{i}r' for i in assmble_list]].mean(axis=1)
Stocks_data_['alpha_nn'] = tl.score_to_rank(Stocks_data_, 'alpha_nn', scale_type='score',)
tl.plot_distribution(Stocks_data_, 'alpha_nn')

Stocks_data_train = Stocks_data_[Stocks_data_.monthid<=train_end_monthid]
Stocks_data_test = Stocks_data_[Stocks_data_.monthid>train_end_monthid]
data_result, _ = tl.to_return_factor_quintile(Stocks_data_train, 'alpha_nn', quantiles=quantiles, weight='ew')
tl.return_performance(data_result, title='alpha_nn')
data_result, _ = tl.to_return_factor_quintile(Stocks_data_test, 'alpha_nn', quantiles=quantiles, weight='ew')
tl.return_performance(data_result, title='alpha_nn')

#%% save data
Stocks_data_.to_parquet('stocks_data_6m12m_alpha1.parquet')
Stocks_data_.to_parquet('stocks_data_6m12m_alpha2.parquet')
Stocks_data_.to_parquet('stocks_data_6m12m_alpha3.parquet')

#%%
Stocks_data_1 = pd.read_parquet('stocks_data_6m12m_alpha1.parquet')

#%% train and prediction of OLS
para = tl.multi_regression(y_train, X_train, add_ones=True, Lasso_alpha=False, wls_weights=None, t_stats=False)
Stocks_data_['alpha_ols'] = Stocks_data_[x_labels].dot(para[1:])

Stocks_data_train = Stocks_data_[Stocks_data_.monthid<=train_end_monthid]
Stocks_data_test = Stocks_data_[Stocks_data_.monthid>train_end_monthid]

data_result, _ = tl.to_return_factor_quintile(Stocks_data_train, 'alpha_ols', quantiles=quantiles, weight='ew')
tl.return_performance(data_result, title='alpha_ols')
data_result, _ = tl.to_return_factor_quintile(Stocks_data_test, 'alpha_ols', quantiles=quantiles, weight='ew')
tl.return_performance(data_result, title='alpha_ols')


#%% model intuition
#model = models[0]
models_selected = [models[i-1] for i in assmble_list]

model_function = ml.model_to_function(models_selected)
#model_function = model_to_function(models[6])
ml.plot_all_variables_relationship(model_function, X_train, bins=10)
ml.plot_interaction_effects(model_function, X_train, bins=6)

#%% look best quintile's score distribution
Stocks_data_.alpha10r.hist(bins=500)
for F in factor_list:
    plt.figure()
    Stocks_data_[Stocks_data_.alpha10r>0.6][F].hist(bins=100)
    plt.title(f'Histogram of {F}')


#%% DIRECT LINEAR TO FINAL LAYER
if 0:
    input_layer = Input(shape=(X_train.shape[1],))
    
    # Define the 3-layer neural network
    x = Dense(4, activation='relu')(input_layer)
    x = Dense(2, activation='relu')(x)
    x = Dense(1)(x)
    
    # Add a linear layer to allow direct influence of x on y
    x_concat = Concatenate()([x, input_layer])
    output = Dense(1, use_bias=False)(x_concat)
    
    # Define the model
    model = Model(inputs=input_layer, outputs=output)
    
    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error')

#%% recreate plot and spread_df (for research)
# still using spread seem to be the best selection
if 0:
    Stocks_data__ = Stocks_data_.loc[stocks_data.index] # select within premium available
    Stocks_data_train = Stocks_data_[Stocks_data_.monthid<=train_end_monthid]
    Stocks_data_test = Stocks_data_[Stocks_data_.monthid>train_end_monthid]
    spread_df = pd.DataFrame(index=range(1, num_run+1))
    
    plot01 = 0
    quantiles = 5
    for i in range(1, num_run+1):
        data_result, _ = tl.to_return_factor_quintile(Stocks_data_train, f'alpha{i}', quantiles=quantiles, weight='ew')
        if plot01:
            tl.return_performance(data_result, title='model')
        spread_diff = tl.ret_geomean(data_result).diff().iloc[1:]
        spread_df.loc[i,'spread'] = spread_diff.sum()
        spread_df.loc[i,'spread2'] = spread_diff.mean() - 0.1*spread_diff.std()
    
        data_result, _ = tl.to_return_factor_quintile(Stocks_data_test, f'alpha{i}', quantiles=quantiles, weight='ew')
        if plot01:
            tl.return_performance(data_result, title='model')
        spread_diff = tl.ret_geomean(data_result).diff().iloc[1:]
        spread_df.loc[i,'spread_out'] = spread_diff.sum()
        spread_df.loc[i,'spread2_out'] = spread_diff.mean() - 0.1*spread_diff.std()
    
    spread_df[['spread','spread_out']].corr(method='spearman')
    spread_df.spread.nlargest(10).index
    
    spread_df.spread_out.nlargest(10).index
    spread_df[['spread2','spread2_out']].corr(method='spearman')
    spread_df.spread2.nlargest(10).index
    spread_df.spread2_out.nlargest(10).index


#%% multi-train old
if 0:
    def ensembled_model_predictions(n_models, data):
        # Note the data here is not for training. Training data is well packaged within model_bct function.
        predictions = []
        models = []
        for _ in range(n_models):
            model, history = model_build_compile_train()
            predictions.append(model.predict(data))
            models.append(model)
        average_predictions = np.mean(predictions, axis=0)
        return average_predictions, predictions, models
    for i in range(3):
        model, history = model_build_compile_train()
    
        Stocks_data_[f'alpha{i}'], _, _ = ensembled_model_predictions(1, Stocks_data_[x_labels])
        tl.plot_distribution(Stocks_data_, f'alpha{i}')
    
        Stocks_data_train = Stocks_data_[Stocks_data_.monthid<=train_end_monthid]
        Stocks_data_test = Stocks_data_[Stocks_data_.monthid>train_end_monthid]
    
        quantiles=3
    
        data_result, _ = tl.to_return_factor_quintile(Stocks_data_train, f'alpha{i}', factor_name_abbr=None, quantiles=quantiles, weight='ew')
        tl.return_performance_relative(data_result, title='model', method='arithmetic')
    
        data_result, _ = tl.to_return_factor_quintile(Stocks_data_test, f'alpha{i}', factor_name_abbr=None, quantiles=quantiles, weight='ew')
        tl.return_performance(data_result, title='model')
    
    
    tl.cross_section_correlation(Stocks_data_, ['alpha0','alpha1'], namexy=None, kind='Rank Correlation', pltclose=0, output_folder=None)
    tl.cross_section_correlation(Stocks_data_, ['alpha1','alpha2'], namexy=None, kind='Rank Correlation', pltclose=0, output_folder=None)
    tl.cross_section_correlation(Stocks_data_, ['alpha0','alpha2'], namexy=None, kind='Rank Correlation', pltclose=0, output_folder=None)
    
    
    xxx = tl.cross_section_correlation(Stocks_data_, ['alpha1','alpha2'], namexy=None, kind='Rank Correlation', pltclose=0, output_folder=None)
    xxx.mean()
    Stocks_data_['alpha1r'] = tl.score_to_rank(Stocks_data_, 'alpha1', scale_type='score')
    Stocks_data_['alpha2r'] = tl.score_to_rank(Stocks_data_, 'alpha2', scale_type='score')
    Stocks_data_[['alpha1r','alpha2r']].corr()




#%%
tl.plot_distribution(Stocks_data_, 'M')
tl.plot_distribution(Stocks_data_, 'alpha_nn')
tl.plot_distribution(Stocks_data_, 'alpha_ols')

#%%
if 0:
    Stocks_data_train[[y_label,'alpha']].corr()
    Stocks_data_train[[y_label,'alpha_ols']].corr()
    Stocks_data_train[[y_label,'Q']].corr()
    
    Stocks_data_test[[y_label,'alpha']].corr()
    Stocks_data_test[[y_label,'alpha_ols']].corr()
    Stocks_data_test[[y_label,'Q']].corr()


#%%
if 0:
    ml.plot_fitness(Stocks_data_train['alpha'], y_train, 'In-sample')
    ml.plot_fitness(Stocks_data_test['alpha'], y_test, 'Out-sample')



#%% earlier test
if 0:
    #% in-sample performance (OLS)
    quantiles=3
    data_result, _ = tl.to_return_factor_quintile(Stocks_data_train, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
    tl.return_performance_relative(data_result, title='just Q', method='arithmetic')
    data_result, _ = tl.to_return_factor_quintile(Stocks_data_train, 'alpha_ols', factor_name_abbr=None, quantiles=quantiles, weight='ew')
    tl.return_performance_relative(data_result, title='model', method='arithmetic')
    
    #% in-sample performance
    quantiles=3
    data_result, _ = tl.to_return_factor_quintile(Stocks_data_train, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
    tl.return_performance_relative(data_result, title='just Q', method='arithmetic')
    data_result, _ = tl.to_return_factor_quintile(Stocks_data_train, 'alpha0', factor_name_abbr=None, quantiles=quantiles, weight='ew')
    tl.return_performance_relative(data_result, title='model', method='arithmetic')
    # data_result, _ = tl.to_return_factor_quintile(Stocks_data_, 'alpha4', factor_name_abbr=None, quantiles=quantiles, weight='ew')
    # tl.return_performance_relative(data_result, title='model', method='arithmetic')
    print(model.trainable_weights)
    
    
    #% test/out sample performance
    xxx = Stocks_data_test[Stocks_data_test.monthid==202312]
    quantiles=[0,0.6,0.8,1]
    quantiles=2
    data_result, _ = tl.to_return_factor_quintile(Stocks_data_test, 'Q', factor_name_abbr=None, quantiles=quantiles, weight='ew')
    #tl.return_performance_relative(data_result, title='just Q', method='arithmetic')
    tl.return_performance(data_result, title='just Q')
    data_result, _ = tl.to_return_factor_quintile(Stocks_data_test, 'alpha0', factor_name_abbr=None, quantiles=quantiles, weight='ew')
    #tl.return_performance_relative(data_result, title='model', method='arithmetic')
    tl.return_performance(data_result, title='model')
    data_result, _ = tl.to_return_factor_quintile(Stocks_data_test, 'alpha_ols', factor_name_abbr=None, quantiles=quantiles, weight='ew')
    #tl.return_performance_relative(data_result, title='ols', method='arithmetic')
    tl.return_performance(data_result, title='ols')








