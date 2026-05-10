import joblib
import numpy as np

# Load model
model = joblib.load('../models/customer_purchase_model.pkl')

scaler = joblib.load('../models/scaler.pkl')

# Example customer
customer_data = np.array([[35, 1, 50000, 5, 10]])

# Scale
customer_data = scaler.transform(customer_data)

# Predict
prediction = model.predict(customer_data)

if prediction[0] == 1:
    print('Customer Will Purchase')

else:
    print('Customer Will NOT Purchase')