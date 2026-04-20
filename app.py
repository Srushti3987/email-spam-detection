import streamlit as st
import pickle
import re
import nltk
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords
# Download stopwords
nltk.download('stopwords')

# Load model
model = load_model("spam_model.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Preprocessing
def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+', ' linktoken ', text)
    text = re.sub(r'\S+@\S+', ' emailtoken ', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]

    return " ".join(words)

# Rule-based detection
def rule_based_check(text):
    suspicious_words = [
        "urgent", "immediate", "verify", "update",
        "account", "click", "link", "suspend",
        "restricted", "confirm", "security"
    ]

    count = sum(word in text.lower() for word in suspicious_words)

    if "http" in text and count >= 2:
        return True
    return False

# Prediction
def predict_spam(text):
    if rule_based_check(text):
        return "🚨 Spam", 1.0

    text_clean = preprocess(text)
    seq = tokenizer.texts_to_sequences([text_clean])
    padded = pad_sequences(seq, maxlen=500)
    pred = model.predict(padded)

    prob = float(pred[0][0])

    if prob > 0.5:
        return "🚨 Spam", prob
    else:
        return "✅ Not Spam", prob

# UI DESIGN
# frontend

st.set_page_config(page_title="Spam Detector", page_icon="📧")

st.title("📧 Email Spam Detector")
st.write("Detect whether an email is Spam or Not using AI + Rules")

# Input box
email_input = st.text_area("Paste your email here:", height=200)

# Buttons
col1, col2 = st.columns(2)

with col1:
    check = st.button("Check Email")

with col2:
    sample = st.button("Try Sample Email")

# Sample email
if sample:
    email_input = """
    Subject: Action Required

    Dear User,
    Please verify your account immediately to avoid suspension.

    Click here:
    http://secure-login-update.com
    """
    st.text_area("Sample Email:", email_input, height=200)

# Prediction
if check and email_input:
    result, confidence = predict_spam(email_input)

    st.subheader("Result:")

    if "Spam" in result:
        st.error(result)
    else:
        st.success(result)

    st.write(f"Confidence Score: {confidence*100:.2f}%")