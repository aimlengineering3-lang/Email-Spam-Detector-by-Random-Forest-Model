import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# load data
df = pd.read_csv("CEAS_08_small.csv")

# cleaning
df = df.drop_duplicates()

df["subject"] = df["subject"].fillna("")
df["body"] = df["body"].fillna("")
df["receiver"] = df["receiver"].fillna("")

# features
df["subject_length"] = df["subject"].apply(len)
df["body_length"] = df["body"].apply(len)
df["has_url"] = df["urls"].fillna(0)
df["subject_missing"] = (df["subject"] == "").astype(int)
df["receiver_missing"] = (df["receiver"] == "").astype(int)

# X and y
X = df[
    [
        "subject_length",
        "body_length",
        "has_url",
        "subject_missing",
        "receiver_missing"
    ]
]

y = df["label"]

# model
model = RandomForestClassifier()

model.fit(X, y)

# ---------------- UI ----------------
st.title("📧 Email Spam Checker (Random Forest)")

st.write("""
Paste an email below to check whether it looks safe or spam.
""")

# examples
example = st.selectbox(
    "Try Example Emails",
    [
        "Select",
        "Safe Email",
        "Spam Email"
    ]
)

subject = ""
body = ""
urls = ""
receiver = ""

if example == "Safe Email":
    subject = "Project Meeting Tomorrow"
    body = "Hi team, we will meet tomorrow at 10 AM."
    urls = ""
    receiver = "team@example.com"

elif example == "Spam Email":
    subject = "Congratulations! You Won"
    body = "Claim your free reward now by clicking the link."
    urls = "http://fake-link.com"
    receiver = "spam@example.com"

# user input
subject_input = st.text_input("Subject", subject)

body_input = st.text_area("Email Content", body)

urls_input = st.text_input("Links", urls)

receiver_input = st.text_input("Sender Email", receiver)

# prediction
if st.button("Check Email"):

    input_data = pd.DataFrame([[
        len(subject_input),
        len(body_input),
        1 if "http" in urls_input else 0,
        1 if subject_input == "" else 0,
        1 if receiver_input == "" else 0
    ]], columns=X.columns)

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ Spam Email")
    else:
        st.success("✅ Safe Email")