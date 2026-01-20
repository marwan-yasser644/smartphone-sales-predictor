# train_model.py
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
import pandas as pd
import numpy as np

# 1) Load your CSV
data = pd.read_csv(r"D:\smartphone_sales_dataset.csv") 

print("Columns:", data.columns.tolist())  

# 2) Features: 
X = data[[
    'Brand',
    'RAM_GB',
    'Storage_GB',
    'Screen_Size',
    'Price_USD',
    'Battery_mAh',
    'OS',
    'Rating',
    'Quantity_Sold'
]]

y = np.log1p(data['Quantity_Sold'])

# 4) Column types
cat_cols = ['Brand', 'OS']
num_cols = ['RAM_GB', 'Storage_GB', 'Screen_Size',
            'Price_USD', 'Battery_mAh', 'Rating']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first'), cat_cols),
    ]
)

# 5) Fit preprocessor
X_processed = preprocessor.fit_transform(X)

# 6) Build & train Keras model
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_processed.shape[1],)),
    Dense(64, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X_processed, y, epochs=100, batch_size=32, validation_split=0.2)

# 7) Save model + preprocessor
model.save('salary_predictor.keras')
joblib.dump(preprocessor, 'salary_preprocessor.joblib')

print("✅ Saved: salary_predictor.keras, salary_preprocessor.joblib")
