import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# Load the dataset
#data = pd.read_csv('house_prices.csv')
# creating a sample dataset for demonstration 
data = {
    'Area': [1000, 1500, 1800, 2400, 3000, 3500],
    'Bedrooms': [2, 3, 3, 4, 4, 5],
    'Price': [150000, 200000, 250000, 300000, 350000, 400000]
}
df = pd.DataFrame(data)
print(df)


#features is like in put we are providing to the the model we need to define the features 
#label is the output we are expecting from the model
#let's define our features and label.
x = df[['Area', 'Bedrooms']] #Features
y = df['Price']              #Label

# Split the dataset into training and testing sets
# We will use the 70% data for training and 30% for testing 
# so to split the data we just need to pass below code . it means 0.3 is for testing and 0.7 for training 
#here random_state is used to ensure reproducibility of the results. means every time we run the code we will get the same split of data.
#in easy word random stata is like saying computer to use the same random numbers every time we run the code.

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

#Now let's train the model we are going to use Linear Regression Model for this task 
model = LinearRegression()
model.fit(x_train, y_train)

#we use the trained model to predict the results for unseen data . later it will help us to evaluate the model
y_pred = model.predict(x_test)

# Evaluate the model, HERE WE ARE GOING TO CHECK HOW GOOD OUR MODEL IS
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Mean Squared Error: {mse}')
print(f'R^2 Score: {r2}')

# Let's use our model to predict the price of a house with specific features
new_house = pd.DataFrame({'Area':[2000], 'Bedrooms':[3]})
predicted_price = model.predict(new_house)
print(f'Predicted price for the new house:',predicted_price)

# Visualize the results
plt.scatter(df['Area'], df['Price'], color='blue')
plt.xlabel('Area (sq ft)')
plt.ylabel('Price')
plt.title('Area vs Price')
plt.show()