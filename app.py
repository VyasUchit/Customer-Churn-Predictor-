import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("customer_churn_rf_model.pkl")

if "page" not in st.session_state:
    st.session_state.page = "Home"

# Sidebar Navigation

st.sidebar.title("📌 Navigation")

if st.sidebar.button("🏠 Home"):
    st.session_state.page = "Home"

if st.sidebar.button("📊 Dashboard"):
    st.session_state.page = "Dashboard"

if st.sidebar.button("🎯 Predict"):
    st.session_state.page = "Predict"


# Page 1 --> Home Page

if st.session_state.page == "Home":
    st.title("📉 Customer Churn Prediction System")
    st.markdown("### 🚀 Predict. Understand. Retain Customers.")

    # small animation effect
    with st.spinner("Loading system..."):
        st.progress(100)

    st.success("System Ready ✅")

    st.divider()

    # 🔥 Feature Cards (UI Style)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("## 📊")
        st.markdown("### Real-time Prediction")
        st.write("Instantly predict customer churn using ML model.")

    with col2:
        st.markdown("## 🧠")
        st.markdown("### Smart Insights")
        st.write("Understand customer behavior patterns.")

    with col3:
        st.markdown("## ⚡")
        st.markdown("### Fast & Simple UI")
        st.write("Clean and interactive Streamlit interface.")

    st.divider()

    # 🎯 Goal Section (animated feel)
    st.markdown("## 🎯 Goal")
    st.info("Help businesses reduce customer loss using data-driven insights.")

    st.divider()

    # 👨‍💻 Developer Section
    st.markdown("## 👨‍💻 Developer")
    st.success("Uchit Vyas")

    # small UI feedback animation
    st.toast("Welcome to Churn Prediction System 🚀")

# Page 2 --> Dashboard

if st.session_state.page == "Dashboard":
    st.title("📊 Analytics Dashboard")

    st.subheader("Feature Importance")
    
    import matplotlib.pyplot as plt

    importances = model.feature_importances_
    features = model.feature_names_in_

    df = pd.DataFrame({
        "Feature" : features,
        "Importance" : importances
    }).sort_values("Importance")

    fig, ax = plt.subplots()
    ax.barh(df["Feature"],df["Importance"])
    st.pyplot(fig)

    st.subheader("Churn Distribution")

    data = pd.read_csv("full_data.csv")
    churn_counts = data["Churn"].value_counts()

    fig,ax = plt.subplots()
    ax.bar(churn_counts.index,churn_counts.values)
    ax.set_xlabel("Churn")
    ax.set_ylabel("Count")
    ax.set_title("Churn vs no Churn Distribution")
    st.pyplot(fig)

    st.subheader("Model Insights")
    st.write("Here you can add more graphs like Subscription vs churn etx...")


# Page 3 --> Prediction

if st.session_state.page == "Predict":
    st.title("🎯 Customer Churn Prediction System")


    st.write("Enter customer details below and predict whether the customer will churn or not.")

    st.divider()

    # Input Section
    st.subheader("Enter Customer Information")

    age = st.number_input("Age"
                            ,min_value = 18,
                                max_value = 100,
                                value = 30,
                                help = "Age of the customer")

    gender = st.selectbox("Gender",
                            options = ["Male","Female"],
                            help = "Gender of the Customer")
    gender_map = {
        "Female" : 0,
        "Male" : 1
    }
    gender = gender_map[gender]


    tenure = st.number_input("Tenure",min_value = 0,
                                max_value = 100,
                                value = 12,
                                help = "Number of months the customer has been with the company")
                                
    usage_frequency = st.number_input("Usage Frequency",
                                        min_value = 0,
                                        max_value = 10,
                                        value = 5,
                                        help = "How frequently the customer uses the service")

    st.divider()    
    st.subheader("Service Information")

    support_calls = st.number_input("Support Calls",
                                        min_value = 0,
                                        value = 2
                                        ,help = "Number of support calls made by the customer")

    payment_delay = st.number_input("Payment Delay",
                                    min_value = 0,
                                    value = 5,
                                    help = "Number of times the customer has delayed payment"
                                )

    subscription_type = st.selectbox("Subscription Type",
                                    options = ["Basic","Standard","Premium"],
                                    help = "Type of subscription the customer has")
    subscription_map = {
        "Basic": 0,
        "Standard": 1,
        "Premium": 2
    }  
    subscription_type = subscription_map[subscription_type]


    contract_length = st.selectbox("Contract Length",
                                options = ["Annual","Quarterly","Monthly"],
                                help = "Contract duration (Monthly, Quarterly, Annual)")
    contract_map = {
        "Annual": 0,
        "Monthly": 1,
        "Quarterly": 2
    }
    contract_length = contract_map[contract_length]

    st.divider()
    st.subheader("Financial Information")

    total_spend = st.number_input("Total Spend",
                                min_value = 0.0,
                                value = 1000.0,
                                help = " Total amount spent by customer in dollars")

    last_interaction = st.number_input("Last Interaction",
                                    min_value = 0,
                                    value = 30,
                                    help = "Number of days since the last interaction with the customer")


    # Prediction 

    
    if st.button("🔍 Predict Churn"):

        feature_names = [
            "Age",
            "Gender",
            "Tenure",
            "Usage Frequency",
            "Support Calls",
            "Payment Delay",
            "Subscription Type",
            "Contract Length",
            "Total Spend",
            "Last Interaction"
        ]

        input_data = pd.DataFrame([[ 
            age,
            gender,
            tenure,
            usage_frequency,
            support_calls,
            payment_delay,
            subscription_type,
            contract_length,
            total_spend,
            last_interaction
        ]], columns=feature_names)


        st.divider()

        st.subheader("Prediction Result")

        input_data = input_data.reindex(model.feature_names_in_, axis=1)

        prediction = model.predict(input_data)

        # Probability
        proba = model.predict_proba(input_data)[0][1]
        
        if prediction[0] == 1:
            st.error(f"⚠️ Customer is likely to CHURN ({proba:.2%})")
        else:
            st.success(f"✅ Customer will STAY ({(1-proba):.2%} confidence)")
        st.divider()

        st.subheader("Customer Details Entered")

        st.dataframe(input_data,use_container_width=True)
