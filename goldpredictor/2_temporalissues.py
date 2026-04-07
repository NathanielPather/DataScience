import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

filepath = 'finalgolddata.csv'
golddata = pd.read_csv(filepath)

#print(golddata.describe())
golddata = golddata.dropna()

y = golddata['Close']
X = golddata[['Open', 'High', 'Low', 'Volume']]

#Bad as this shuffles time
#Leads to data leakage - train on future, predict the past
X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=1)

golddata['Date'] = pd.to_datetime(golddata['Date'])
dates = golddata['Date']
dates_train, dates_val = train_test_split(dates, test_size=0.2, random_state=1)
print("Original dates (first 10):")
print(dates.head(10))

print("\nTrain dates (first 10):")
print(dates_train.head(10))

print("\nTest dates (first 10):")
print(dates_val.head(10))
