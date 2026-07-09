import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from statsmodels.stats.outliers_influence import variance_inflation_factor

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

X = df[['total_fat', 'total_carb', 'protein', 'sodium', 'restaurant', 'item_category']]
y = df['calories']
X_code = pd.get_dummies(X, columns=['restaurant', 'item_category'], drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(X_code, y, test_size=0.2, random_state=42)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
print(mean_absolute_error(y_test, lr_pred))
print(r2_score(y_test, lr_pred))
coefficients = pd.DataFrame({
    'Feature': X_code.columns,
    'Coefficient': lr_model.coef_
})
print(coefficients.sort_values(by='Coefficient', ascending=False).to_string(index=False))
print(f"Свободный член: {lr_model.intercept_:.2f}")
















































