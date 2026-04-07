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

#Bad as this shuffles time
#Leads to data leakage - train on future, predict the past
X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=1)

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)
prediction = model.predict(X_val)

print(mean_absolute_error(y_val, prediction))