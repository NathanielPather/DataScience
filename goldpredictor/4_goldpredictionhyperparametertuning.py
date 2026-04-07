import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

filepath = 'finalgolddata.csv'
golddata = pd.read_csv(filepath)

#print(golddata.describe())
golddata = golddata.dropna()

y = golddata['Close']
X = golddata[['Open', 'High', 'Low', 'Volume']]

split_index = int(len(golddata) * 0.8)
X_train, X_val = X[:split_index], X[split_index:]
y_train, y_val = y[:split_index], y[split_index:]

param_grid = {
    'n_estimators': [100, 200, 500],
    'max_depth': [5, 10, 15, None]
}
#scoring - how model performance is measured
#cross validation folds - Split data into 3 parts, train on 2, validate on 1
#3 iterations
# Iteration 1: Train = [Fold2, Fold3], Validate = [Fold1]
# Iteration 2: Train = [Fold1, Fold3], Validate = [Fold2]
# Iteration 3: Train = [Fold1, Fold2], Validate = [Fold3]
grid = GridSearchCV(RandomForestRegressor(random_state=1), param_grid, scoring='neg_mean_absolute_error', cv=3)
grid.fit(X_train, y_train)

print(grid.best_params_)
#{'max_depth': 15, 'n_estimators': 100}