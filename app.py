import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ---------------- LOAD DATA ----------------
df = pd.read_csv("CEAS_08_small.csv")

df = df.drop_duplicates()

df["subject"] = df["subject"].fillna("")
df["body"] = df["body"].fillna("")

# ---------------- FEATURES ----------------
df["subject_length"] = df["subject"].apply(len)
df["body_length"] = df["body"].apply(len)
df["has_url"] = df["urls"].fillna(0)
df["subject_missing"] = (df["subject"] == "").astype(int)

X = df[
    [
        "subject_length",
        "body_length",
        "has_url",
        "subject_missing"
    ]
]

y = df["label"]

# ---------------- MODEL ----------------
model = RandomForestClassifier()
model.fit(X, y)

# ---------------- UI ----------------
st.title("📧 Email Spam Detector (Random Forest)")

st.write("Paste an email and check if it's spam or safe.")

# ---------------- INPUT ----------------
subject_input = st.text_input("Subject")
body_input = st.text_area("Email Content")
urls_input = st.text_input("Links (optional)")

# ---------------- PREDICTION ----------------
if st.button("Check Email"):

    input_data = pd.DataFrame([[
        len(subject_input),
        len(body_input),
        1 if "http" in urls_input else 0,
        1 if subject_input == "" else 0
    ]], columns=[
        "subject_length",
        "body_length",
        "has_url",
        "subject_missing"
    ])

    prediction = model.predict(input_data)

    st.subheader("Result:")

    if prediction[0] == 1:
        st.error("⚠️ Spam Email")
    else:
        st.success("✅ Safe Email")
