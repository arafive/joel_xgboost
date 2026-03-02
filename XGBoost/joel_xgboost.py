
import xgboost as xgb
import optuna
from sklearn.metrics import r2_score  # best 1
from sklearn.metrics import mean_squared_error  # 0-inf
from sklearn.metrics import mean_absolute_error  # 0-inf
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import os
import random
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')


os.chdir('/home/daniele/Altro/Joel/XGBoost')
work_dir = os.getcwd()

seed = 777
random.seed(seed)

#%%
# file_data = 'table_out_600.dat'
file_data = 'table_out_600outliers.dat'

try:
    data = pd.read_fwf(f'{work_dir}/{file_data}', usecols=['%eval_id', 'interface', 'x1',
                       'x2', 'x3', 'x4', 'obj_fn_1', 'obj_fn_2', 'obj_fn_3'], index_col=0)
except ValueError:
    data = pd.read_fwf(f'{work_dir}/{file_data}')
    tmp = data['x4             obj_fn_1'].str.split(expand=True)
    data['x4'] = tmp[0].astype(float)
    data['obj_fn_1'] = tmp[1].astype(float)
    data = data.drop(['x4             obj_fn_1'], axis=1)

data = data.drop(['interface'], axis=1)
data = data.rename(columns={'obj_fn_1': 'Lift', 'obj_fn_2': 'Drag', 'obj_fn_3': 'Momentum'})

val_model = data.loc[data['Lift'] == 1]
data = data.drop(val_model.index)

# !!! Bisogna fare un outlier detection su obj_fn_3

# 'obj_fn_1', 'obj_fn_2', 'obj_fn_3' -> 'LIFT', 'DRAG', 'MOMENTUM'

X = data[['x1', 'x2', 'x3', 'x4']]
y = data[['Lift', 'Drag', 'Momentum']]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

# https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBRegressor
model = XGBRegressor()

for obj in ['Lift']:
    model.fit(X_train, y_train[obj])

    pred = model.predict(X_test)
    y_true = y_test[obj]
    dict_errori = {'MAE': mean_absolute_error(y_true, pred),
                   'MSE': mean_squared_error(y_true, pred),
                   'RMSE': np.sqrt(mean_squared_error(y_true, pred)),
                   'R2': r2_score(y_true, pred),
                   # 'Accuracy 1': 100 - (np.mean(np.abs((y_true - pred) / y_true)) * 100),
                   # 'Accuracy 2': (np.mean(np.abs((y_true - pred) / y_true))),
                   }

    print(file_data)
    errori = pd.DataFrame.from_dict(dict_errori, orient='index', columns=[f'Errors {obj}'])
    print(f'\n{errori}')

    # Feature importance
    fi = model.get_booster().get_score(importance_type='gain')
    fi = pd.DataFrame(data=fi.values(), index=fi.keys(), columns=['gain']).sort_values(by='gain', ascending=False)
    fi.nlargest(4, columns='gain').plot(kind='barh')
    plt.title(file_data)
    plt.show()
    plt.close()

    '''
    
My quality metrics:


#Measuring Goodness of fit in Training data
from sklearn import metrics
print('R2 Value (Training data):',metrics.r2_score(y_train, XGB.predict(X_train)))

#Measuring accuracy on Testing Data
print('Accuracy (Test data) %',100 - (np.mean(np.abs((y_test - prediction) / y_test)) * 100))
print('Accuracy (Test data)',(np.mean(np.abs((y_test - prediction) / y_test))))

    '''

print('\n\nDone')

#%% Ottimizzazione dei parametri
def objective(trial):
    param = {
        'booster': trial.suggest_categorical('booster', ['gbtree', 'gblinear', 'dart']),
        'gamma': trial.suggest_float('gamma', 0.0, 1.0),
        'n_estimators': trial.suggest_int('n_estimators', 50, 1000),
        'max_depth': trial.suggest_int('max_depth', 1, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.1),
    }
    
    model = XGBRegressor(**param)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return mean_squared_error(y_test, y_pred)

study = optuna.create_study(direction='minimize', study_name='regression')
study.optimize(objective, n_trials=100, timeout=600)

print('Best parameters', study.best_params)
print('Best trial')
best = study.best_trial

#%% Uso i best parameter
for obj in ['Lift']:
    model = XGBRegressor(**best.params)

    model.fit(X_train, y_train[obj])

    pred = model.predict(X_test)
    y_true = y_test[obj]
    dict_errori = {'MAE': mean_absolute_error(y_true, pred),
                   'MSE': mean_squared_error(y_true, pred),
                   'RMSE': np.sqrt(mean_squared_error(y_true, pred)),
                   'R2': r2_score(y_true, pred),
                   # 'Accuracy 1': 100 - (np.mean(np.abs((y_true - pred) / y_true)) * 100),
                   # 'Accuracy 2': (np.mean(np.abs((y_true - pred) / y_true))),
                   }

    print(file_data)
    errori = pd.DataFrame.from_dict(dict_errori, orient='index', columns=[f'Errors {obj}'])
    print(f'\n{errori}')

    # Feature importance
    fi = model.get_booster().get_score(importance_type='gain')
    fi = pd.DataFrame(data=fi.values(), index=fi.keys(), columns=['gain']).sort_values(by='gain', ascending=False)
    fi.nlargest(4, columns='gain').plot(kind='barh')
    plt.title(file_data)
    plt.show()
    plt.close()
