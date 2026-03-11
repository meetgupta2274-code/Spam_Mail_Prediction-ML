import streamlit as st
import pickle

# Load model
model = pickle.load(open("models/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

# Page config
st.set_page_config(
    page_title="Spam Mail Detector",
    page_icon="📧",
    layout="centered"
)

# Title
st.title("📧 Spam Mail Detection System")
st.markdown("Detect whether an email message is **Spam or Ham** using Machine Learning.")

# Sidebar
st.sidebar.header("About")
st.sidebar.write("""
This ML app detects spam emails using:

• TF-IDF Vectorization  
• Logistic Regression  

Built with **Scikit-learn** and **Streamlit**
""")

# Input
email_text = st.text_area(
    "Enter Email Message",
    height=200,
    placeholder="Type or paste an email message here..."
)

# Predict button
if st.button("Analyze Email"):

    if email_text.strip() == "":
        st.warning("Please enter an email message.")
    else:
        email_features = vectorizer.transform([email_text])
        prediction = model.predict(email_features)

        if prediction[0] == 1:
            st.success("✅ This is a Ham (Legitimate) Email")
        else:
            st.error("🚨 This is a Spam Email")

# Footer
st.markdown("---")
st.caption("Machine Learning Spam Detection Project")