import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from statsmodels.stats.outliers_influence import variance_inflation_factor
import optuna
import xgboost as xgb
import lightgbm as lgb
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import  VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold


np.random.seed(42)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.expand_frame_repr', False)
sns.set_theme(style="darkgrid")

df = pd.read_csv('fastfood.csv')
print(df.head())
print(df.describe())
print(df.info())
print(df.isnull().sum())
print(df.columns)
print(df['item'].sample(20))
print(df['restaurant'].unique())
max_colories_idx = df['calories'].idxmax()
max_colories_item = df.loc[max_colories_idx]

df.drop_duplicates()
sns.boxplot(x=df['calories'])
#plt.show()
print(df[df['calories'] > 2000][['restaurant', 'item','calories']])
df = df.drop(index=39)
df = df.drop(index=192)

zero_collumns = ['vit_a', 'vit_c', 'calcium']
df[zero_collumns] = df[zero_collumns].fillna(0)
median_columns = ['fiber', 'protein']
for col in median_columns:
    df[col] = df[col].fillna(df.groupby('restaurant')[col].transform('median'))
print(df.isna().sum())


def categorize_item(name):
    name_lower = str(name).lower()

    if 'burger' in name_lower or 'cheeseburger' in name_lower:
        return 'Burger'
    elif 'sandwich' in name_lower or 'sub' in name_lower or 'reuben' in name_lower or 'b.l.t.' in name_lower:
        return 'Sandwich'
    elif 'taco' in name_lower or 'crunchwrap' in name_lower or 'quesalupa' in name_lower or 'burrito' in name_lower:
        return 'Mexican'
    elif 'pizza' in name_lower:
        return 'Pizza'
    elif 'chicken' in name_lower or 'tenders' in name_lower or 'nuggets' in name_lower:
        return 'Chicken'
    elif 'salad' in name_lower:
        return 'Salad'
    elif 'fries' in name_lower or 'potato' in name_lower or 'onion ring' in name_lower:
        return 'Sides'
    else:
        return 'Other'

df['item_category'] = df['item'].apply(categorize_item)
print(df['item_category'].value_counts())
vif_columns = ['calories', 'total_fat', 'total_carb', 'protein', 'sodium']
vif_data = df[vif_columns].dropna()
vif_series = pd.Series(
    [variance_inflation_factor(vif_data.values, i) for i in range(vif_data.shape[1])],
    index=vif_data.columns
)
print(vif_series)
#===================================================================

X_no_code = df[['total_fat', 'total_carb', 'protein', 'sodium', 'restaurant', 'item_category']]
y = df['calories']
X = pd.get_dummies(X_no_code, columns=['restaurant', 'item_category'], drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


linear_reg = LinearRegression()
linear_reg.fit(X_train, y_train)
pred_lr = linear_reg.predict(X_test)
print(f'Linear Regression mae: {mean_absolute_error(y_test, pred_lr)}')
print(f'Linear Regression r2: {r2_score(y_test, pred_lr)}')
def parametres(trial, model_name):
    if model_name == 'lr':
        params = {'alpha':trial.suggest_float('lr_alpha', 1e-3, 1e2, log=True), 'random_state':42}
        model = Ridge(**params)
    elif model_name == 'xgb':
        params = {'n_estimators':trial.suggest_int('xgb_n_estimators', 70, 200),'max_depth':trial.suggest_int('xgb_max_depth', 1, 4),'learning_rate':trial.suggest_float('xgb_learning_rate', 0.001, 1.5), 'subsample':trial.suggest_float('xgb_subsample', 0.7, 1.0), 'eval_metric':'rmse', 'random_state':42, 'n_jobs':1, 'early_stopping_rounds':50, 'objective':'reg:squarederror'}
        model = xgb.XGBRegressor(**params)
    elif model_name == 'lgb':
        params = {'n_estimators':trial.suggest_int('lgb_n_estimators', 70, 200),'max_depth':trial.suggest_int('lgb_max_depth', 1, 4),'learning_rate':trial.suggest_float('lgb_learning_rate', 0.001, 1.5), 'subsample':trial.suggest_float('lgb_subsample', 0.7, 1.0), 'objective':'regression', 'random_state':42, 'n_jobs':1, 'verbose':-1, 'eval_metric':'rmse'}
        model = lgb.LGBMRegressor(**params)
    cv = KFold(n_splits=2, shuffle=True, random_state=42)
    scores = []
    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
        if model_name in ['lr']:
            scaler_cv = StandardScaler()
            X_tr = scaler_cv.fit_transform(X_tr)
            X_val = scaler_cv.transform(X_val)

        if model_name == 'lr':
            model.fit(X_tr, y_tr)
            pred= model.predict(X_val)
            scores.append(r2_score(y_val, pred))
        elif model_name == 'xgb':
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            pred = model.predict(X_val)
            scores.append(r2_score(y_val, pred))
        elif model_name == 'lgb':
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
            pred = model.predict(X_val)
            scores.append(r2_score(y_val, pred))
    return np.mean(scores)
lr_study = optuna.create_study(direction='maximize')
lr_study.optimize(lambda trial: parametres(trial, 'lr'), n_jobs = -1, n_trials = 30)
print(f'Best lr: {lr_study.best_value*100:.4f}')
xgb_study = optuna.create_study(direction='maximize')
xgb_study.optimize(lambda trial: parametres(trial, 'xgb'), n_jobs = -1, n_trials = 30)
print(f'Best xgb: {xgb_study.best_value*100:.4f}')
lgb_study = optuna.create_study(direction='maximize')
lgb_study.optimize(lambda trial: parametres(trial, 'lgb'), n_jobs = -1, n_trials = 30)
print(f'Best lgb: {lgb_study.best_value*100:.4f}')

lr_best_params = {k.replace('lr_', ''): v for k, v in lr_study.best_params.items()}
xgb_best_params = {k.replace('xgb_', ''): v for k, v in xgb_study.best_params.items()}
lgb_best_params = {k.replace('lgb_', ''): v for k, v in lgb_study.best_params.items()}

xgb_best_params.update({'objective': 'reg:squarederror', 'random_state': 42})
lgb_best_params.update({'objective': 'regression', 'random_state': 42, 'verbose': -1})
lr_best_params.update({'random_state': 42})

lr_best_model = make_pipeline(StandardScaler(), Ridge(**lr_best_params))
xgb_best_model = xgb.XGBRegressor(**xgb_best_params)
lgb_best_model = lgb.LGBMRegressor(**lgb_best_params)

ansamble = VotingRegressor(estimators=[('lr', lr_best_model), ('xgb', xgb_best_model), ('lgb', lgb_best_model)])
ansamble.fit(X_train, y_train)
final_pred = ansamble.predict(X_test)
print(f'Final mae: {mean_absolute_error(y_test, final_pred)}')
print(f'Final r2: {r2_score(y_test, final_pred)}')













































