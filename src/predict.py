import pickle

model = pickle.load(open("models/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

email = ["Congratulations! You have won a free iPhone. Click the link now."]

email_features = vectorizer.transform(email)

prediction = model.predict(email_features)

if prediction[0] == 1:
    print("Ham Mail")
else:
    print("Spam Mail")