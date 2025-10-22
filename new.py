import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
data = pd.read_csv('BostonHousing.csv')
data.drop('medv',axis=1)
X = data.iloc[:,:-1]
Y = data.iloc[:,-1]
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size = 0.3, random_state = 42)
from sklearn.preprocessing import StandardScaler

#Standardize features (X)
scaler_x = StandardScaler()
x_train = scaler_x.fit_transform(x_train)

x_test = scaler_x.transform(x_test)