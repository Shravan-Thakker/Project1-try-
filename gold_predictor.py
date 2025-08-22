import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

df = pd.read_csv('gld_price_data.csv')
# checking the data 
#print(df.head())
#print(df.info())
#print(df.isnull().sum())
#print(df.describe())

#checking co-relartion between all features 
df1 = df.drop('Date', axis='columns')
#print(df1.corr())


X = df.drop(['Date','GLD'],axis='columns')
Y = df['GLD']

#print(X.describe)
#print(Y.describe)

X_train , X_test , y_train , y_test = train_test_split(X,Y,random_state=2,test_size=0.2)

model = RandomForestRegressor()
model.fit(X_train,y_train)
print('model accurecy = ' ,model.score(X_test,y_test))

#Plot and Check where our model makes mistakes 
Y_test = list(y_test)
test_data_prediction = model.predict(X_test)
plt.plot(Y_test, color='blue', label = 'Actual Value')
plt.plot(test_data_prediction, color='green', label='Predicted Value')
plt.title('Actual Price vs Predicted Price')
plt.xlabel('Number of values')
plt.ylabel('GLD Price')
plt.legend()
plt.show()

SPX = float(input("enter SPX = "))
USO = float(input("enter USO = "))
SLV = float(input("enter SLV = "))
EbyU = float(input("enter EU/US = "))
#print("the price of GOLD for given data will be : ", model.predict([[1447.160034,78.470001,15.18,1.471692]]))

prediction = model.predict([[SPX, USO, SLV, EbyU]])
print("The price of GOLD for given data will be:", prediction[0])