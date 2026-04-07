import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

filepath = 'finalgolddata.csv'
golddata = pd.read_csv(filepath)

#print(golddata.describe())
golddata = golddata.dropna()

y = golddata['Close']
X = golddata[['Open', 'High', 'Low', 'Volume']]

#time based split
#training data set to first 80%
#validation data set to remaining 20%
split_index = int(len(golddata) * 0.8)
X_train, X_val = X[:split_index], X[split_index:]
y_train, y_val = y[:split_index], y[split_index:]

#n_estimator means number of trees
#max_depth means depth of each tree
#hyperparameter tuning problem
model = RandomForestRegressor(n_estimators=200, max_depth=100, random_state=1)
model.fit(X_train, y_train)
prediction = model.predict(X_val)

print(mean_absolute_error(y_val, prediction))