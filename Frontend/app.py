import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('../Backend/models/customer_purchase_model.pkl')
scaler = joblib.load('../Backend/models/scaler.pkl')

# Page configuration
st.set_page_config(
    page_title='Customer Purchase Prediction',
    page_icon='🛒',
    layout='wide'
)

# Title
st.title('🛒 Customer Purchase Prediction Dashboard')

st.markdown(
    'Predict whether a customer will purchase a product using Machine Learning.'
)

# Sidebar Menu
st.sidebar.title('Navigation')

menu = st.sidebar.radio(
    'Select Option',
    ['Prediction', 'Analytics', 'About']
)

# ==========================
# Prediction Page
# ==========================
if menu == 'Prediction':

    st.header('Customer Information')

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            'Age',
            18,
            100,
            25
        )

        gender = st.selectbox(
            'Gender',
            ['Male', 'Female']
        )

        income = st.number_input(
            'Annual Income',
            1000,
            1000000,
            50000
        )

    with col2:

        previous_purchases = st.slider(
            'Previous Purchases',
            0,
            50,
            5
        )

        time_on_website = st.slider(
            'Time On Website (minutes)',
            1,
            60,
            10
        )

        product_category = st.selectbox(
            'Product Category',
            ['Electronics', 'Fashion', 'Home', 'Sports']
        )

    # Manual Encoding
    gender_encoded = 1 if gender == 'Male' else 0

    category_mapping = {
        'Electronics': 0,
        'Fashion': 1,
        'Home': 2,
        'Sports': 3
    }

    product_category_encoded = category_mapping[product_category]

    # Create input array
    input_data = np.array([
        [
            age,
            gender_encoded,
            income,
            previous_purchases,
            time_on_website,
            product_category_encoded
        ]
    ])

    # Scale input
    input_data_scaled = scaler.transform(input_data)

    # Prediction Button
    if st.button('Predict Purchase'):

        prediction = model.predict(input_data_scaled)

        probability = model.predict_proba(input_data_scaled)

        st.subheader('Prediction Result')

        if prediction[0] == 1:
            st.success('✅ Customer Will Purchase')
        else:
            st.error('❌ Customer Will Not Purchase')

        st.write(
            f'Purchase Probability: {probability[0][1] * 100:.2f}%'
        )

# ==========================
# Analytics Page
# ==========================
elif menu == 'Analytics':

    st.header('📊 Analytics Dashboard')

    st.info('Future analytics charts and business insights will appear here.')

    chart_data = pd.DataFrame(
        np.random.randn(20, 3),
        columns=['Sales', 'Customers', 'Revenue']
    )

    st.line_chart(chart_data)

# ==========================
# About Page
# ==========================
elif menu == 'About':

    st.header('ℹ️ About This Project')

    st.write("""
    This Machine Learning project predicts customer purchase behavior.

    ### Technologies Used
    - Python
    - Streamlit
    - Scikit-learn
    - Pandas
    - NumPy

    ### Features
    - Customer Purchase Prediction
    - Probability Score
    - Interactive Dashboard
    - Analytics Visualization

    ### Developed For
    Machine Learning practice and portfolio development.
    """)
    