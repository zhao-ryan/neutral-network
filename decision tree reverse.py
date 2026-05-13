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

def plot_monthid(data):
    data.index = pd.to_datetime(data.index, format='%Y%m')
    ax = data.plot()
    return ax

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
Stocks_org = tl.query(Stocks_org, t=(199912, 202312))


#%% factor processing
#momb_12x1 qual_nm_terd cw
Stocks_trial = Stocks_org.copy()

def score_to_rank(factors, factorname):
    factors_ = factors.copy()
    factors_[factorname] = factors_.groupby('monthid')[factorname].transform(lambda x: x.fillna(x.median()))
    return factors_.groupby('monthid')[factorname].rank(pct=True)

Stocks_trial['L'] = score_to_rank(Stocks_trial, 'ivol')
Stocks_trial['M'] = score_to_rank(Stocks_trial, 'momb_12x1')
Stocks_trial['Q'] = score_to_rank(Stocks_trial, 'qual_nm_terd')
Stocks_trial['QM'] = 0.5*Stocks_trial['M'] + 0.5*Stocks_trial['Q']#.pow(combine_power_i)
Stocks_trial['QM'] = score_to_rank(Stocks_trial, 'QM')
Stocks_trial['B'] = score_to_rank(Stocks_trial, 'cw_beta')

# threshold = Stocks_trial.groupby('monthid')['cw_beta'].transform(lambda x: x.quantile(0.6))

Stocks_trial['B40'] = (Stocks_trial['B'] > 0.6).astype(int)
Stocks_trial['QM30'] = (Stocks_trial['QM'] > 0.7).astype(int)
#Stocks_trial['B40_QM30'] = Stocks_trial['B40']*Stocks_trial['QM30']
threshold = Stocks_trial[Stocks_trial.B40.astype(bool)].groupby('monthid')['QM'].transform(lambda x: x.quantile(0.7))
Stocks_trial['GR'] = ((Stocks_trial['QM']-threshold)>=0).astype(int)
Stocks_trial['LV'] = (Stocks_trial['L'] > 0.9).astype(int)
Stocks_trial['DG'] = ((Stocks_trial['GR'] + Stocks_trial['LV'])>0).astype(int)

xxx = Stocks_trial[Stocks_trial.monthid==200002]
#xxx.sum()



#%% train_test split

Stocks = Stocks_trial.copy() #Stocks[Stocks_trial.monthid==202212]
x_labels = ['Q', 'M', 'B','L']
x_labels = ['QM', 'B','L']
y_label = 'DG'
X = Stocks[x_labels]
y = Stocks[y_label]
# Scale your data
# scaler = StandardScaler()
# X = scaler.fit_transform(X)
# Split your data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.0001, random_state=42)


monthid_list = Stocks.monthid.unique()
random.seed(42)
random.shuffle(monthid_list)
split_point = int(len(monthid_list) * 0.99)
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
model.add(Dense(4, activation='relu', input_shape=(X_train.shape[1],)))
model.add(Dense(4, activation='relu'))
model.add(Dense(4, activation='relu'))
model.add(Dense(4, activation='relu'))
model.add(Dense(2, activation='sigmoid'))
model.add(Dense(1, activation='sigmoid'))  # Output layer with sigmoid activation for binary classification
# Compile the model
model.compile(loss='binary_crossentropy', optimizer='adam',
              metrics=['accuracy',
                       tf.keras.metrics.Precision(), 
                       tf.keras.metrics.Recall(), 
                       #tf.keras.metrics.AUC()
                       ])

if 1:
    # Train with the generators
    model.fit(batch_generator(Stocks_train), 
              steps_per_epoch=len(Stocks_train['monthid'].unique()), 
              epochs=20, 
              validation_data=batch_generator(Stocks_test), 
              validation_steps=len(Stocks_test['monthid'].unique()))

if 0:
    # Train the model
    model.fit_generator(batch_generator(Stocks_trial), 
                        steps_per_epoch=len(Stocks_trial['monthid'].unique()), 
                        epochs=50)

if 0:
    # Train the model
    model.fit(X_train, y_train, epochs=50, batch_size=1000, validation_data=(X_test, y_test))

# Evaluate the model on the test set
loss, accuracy, Precision, Recall = model.evaluate(X_test, y_test)
print('Accuracy: %.2f' % (accuracy*100))

predictions = model.predict(X)
Stocks['Model_prob'] = predictions.flatten()
Stocks['Model_predict'] = (predictions > 0.5).astype(int).flatten()

xxx = Stocks[Stocks.monthid == monthids_test[-1]][[y_label,'Model_prob','Model_predict','LV','GR']]

#%% model validation
Xi = X_test[0:1]
yi = y_test.iloc[0]
model.predict(Xi)


w1 = model.layers[0].get_weights()[0]
b1 = model.layers[0].get_weights()[1]
w2 = model.layers[1].get_weights()[0]
b2 = model.layers[1].get_weights()[1]

a1 = np.maximum(0,Xi.dot(w1)+b1)

a1 = tf.nn.relu(Xi.dot(w1)+b1)
a2 = tf.nn.sigmoid(a1.dot(w2)+b2)

#%%
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pandas as pd
from sklearn import tree
import matplotlib.pyplot as plt

# Assuming you have a DataFrame 'df' with columns 'x1', 'x2', 'label'


# Create a Decision Tree Classifier object
clf = DecisionTreeClassifier(random_state=42)

clf = DecisionTreeClassifier(max_depth=3, min_samples_split=1000, min_samples_leaf=1000, max_features=None, random_state=42, ccp_alpha=0.01)

# Train the model using the training sets
clf.fit(X_train, y_train)

# Predict the labels for the test set
y_pred = clf.predict(X_test)

# Calculate accuracy
print('Accuracy:', accuracy_score(y_test, y_pred))
print('precision:', precision_score(y_test, y_pred))
print('recall:', recall_score(y_test, y_pred))
print('F1:', f1_score(y_test, y_pred))
print('roc_auc:', roc_auc_score(y_test, y_pred))

Stocks['Tree_Predict'] = clf.predict(Stocks[x_labels])
xxx = Stocks[Stocks.monthid == monthids_test[-1]][[y_label,'LV','GR','Tree_Predict']]

#%%
fig, ax = plt.subplots(figsize=(12, 12))  # adjust the size of the plot
tree.plot_tree(clf, ax=ax)
plt.show()
