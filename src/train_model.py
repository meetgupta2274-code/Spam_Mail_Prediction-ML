import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ==========================
# Load Dataset
# ==========================

mail_data = pd.read_csv("dataset/mail_data.csv")

# Replace null values
mail_data = mail_data.where((pd.notnull(mail_data)), '')

# Label Encoding
mail_data.loc[mail_data['Category'] == 'spam', 'Category'] = 0
mail_data.loc[mail_data['Category'] == 'ham', 'Category'] = 1

# Features & Target
X = mail_data['Message']
Y = mail_data['Category']

# Train Test Split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=3
)

# ==========================
# Feature Extraction
# ==========================

vectorizer = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)

X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

Y_train = Y_train.astype('int')
Y_test = Y_test.astype('int')

# ==========================
# Model Training
# ==========================

model = LogisticRegression()

model.fit(X_train_features, Y_train)

# ==========================
# Evaluation
# ==========================

train_pred = model.predict(X_train_features)
test_pred = model.predict(X_test_features)

print("Training Accuracy:", accuracy_score(Y_train, train_pred))
print("Testing Accuracy:", accuracy_score(Y_test, test_pred))

# ==========================
# Save Model & Vectorizer
# ==========================

with open("models/spam_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model saved successfully")