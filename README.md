# 📧 Spam Mail Prediction using Machine Learning

This project builds a **Machine Learning model that detects whether an email message is Spam or Ham (legitimate)** using Natural Language Processing (NLP).

The system analyzes the **text content of emails** and predicts whether the message is **spam or not spam**.
The model is trained using **TF-IDF feature extraction** and **Logistic Regression**, and deployed as an **interactive web application using Streamlit**.

---

# 📊 Dataset

The dataset used in this project contains labeled email messages.

### Dataset Information

* **Dataset:** Email Spam Detection Dataset
* **File:** `mail_data.csv`
* **Total Samples:** ~5572 emails

### Features

| Feature | Description        |
| ------- | ------------------ |
| Message | Email text content |

### Target Variable

| Label    | Meaning                                 |
| -------- | --------------------------------------- |
| Spam (0) | Unwanted promotional or malicious email |
| Ham (1)  | Legitimate email                        |

---

# 🧠 Machine Learning Model

The classification model used in this project is:

**Logistic Regression**

### Feature Engineering

Text data is converted into numerical features using:

**TF-IDF Vectorization**

TF-IDF measures the importance of words in a document relative to the dataset.

### Model Evaluation

| Metric            | Value |
| ----------------- | ----- |
| Training Accuracy | ~96%  |
| Testing Accuracy  | ~96%  |

---

# ⚙️ Technologies Used

The project is implemented using the following technologies:

* **Python**
* **NumPy**
* **Pandas**
* **Scikit-Learn**
* **TF-IDF Vectorizer**
* **Streamlit**

---

# 📁 Project Structure

```
spam-mail-prediction-ml
│
├── dataset
│   └── mail_data.csv
│
├── models
│   ├── spam_model.pkl
│   └── vectorizer.pkl
│
├── src
│   ├── train_model.py
│   ├── predict.py
│   └── app.py
│
├── notebook
│   └── Spam_Mail_Prediction_ML.ipynb
│
├── screenshots
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# 🚀 How to Run the Project

### 1️⃣ Clone the Repository

```
git clone https://github.com/meetgupta2274-code/Spam_Mail_Prediction-ML.git

cd spam-mail-prediction-ml
```

---

### 2️⃣ Create Virtual Environment

```
python -m venv myenv
```

Activate the environment:

Windows

```
myenv\Scripts\activate
```

Mac/Linux

```
source myenv/bin/activate
```

---

### 3️⃣ Install Dependencies

```
pip install -r requirements.txt
```

---

### 4️⃣ Train the Model

Run the training script:

```
python src/train_model.py
```

This will generate the trained model files:

```
models/spam_model.pkl
models/vectorizer.pkl
```

---

### 5️⃣ Run the Web Application

Start the Streamlit app:

```
streamlit run src/app.py
```

The application will start at:

```
http://localhost:8501
```

---

# 🖥️ Web Application

The **Streamlit web interface** allows users to input an email message and instantly receive a prediction.

Users can:

* Enter an email message
* Click **Analyze Email**
* See whether the message is **Spam or Legitimate**

---

# 📈 Future Improvements

Possible improvements for this project:

* Deploy the application online
* Add probability scores for predictions
* Improve text preprocessing
* Experiment with advanced NLP models
* Use deep learning models like **LSTM or Transformers**

---

# 👨‍💻 Author

**Meet Gupta**

B.Tech Artificial Intelligence & Machine Learning
Honors in Data Science
