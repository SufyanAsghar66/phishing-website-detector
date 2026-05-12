# 🛡️ Phishing Website Detector (Flask + Machine Learning)

A Machine Learning powered Flask web application that predicts whether a website URL is **Phishing** or **Legitimate**.

The user simply enters a website link and the trained ML model analyzes the URL and returns the prediction instantly.

---

## 🚀 Project Demo

User enters a URL → Features are extracted → ML model predicts → Result shown on webpage.

---

## ✨ Features

- 🔍 Detect phishing websites from URLs
- 🤖 Machine Learning classification model
- 🌐 Flask web application interface
- 📊 Confusion matrix & feature importance visualization
- ⚡ Fast prediction using saved model
- 🧠 Feature extraction from URL structure

---

## 🧠 How The System Works

1️⃣ User enters a website URL in the web app  
2️⃣ The system extracts important URL features  
3️⃣ Trained machine learning model analyzes features  
4️⃣ App predicts:
- **Legitimate Website ✅**
- **Phishing Website ❌**

---

## 📁 Project Structure
├── app.py # Flask web application
├── model_training.py # Train the ML model
├── feature_extractor.py # Extract features from URLs
├── dataset.csv # Dataset used for training
├── model.pkl # Saved trained model
│
├── templates/ # HTML templates
│ ├── index.html
│ └── result.html
│
├── confusion_matrices.png # Model evaluation
├── feature_importance.png # Important features graph
└── README.md


---

## ⚙️ Installation Guide

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/yourusername/phishing-website-detector-flask-ml.git
cd phishing-website-detector-flask-ml

2️⃣ Create Virtual Environment
python -m venv isproject

3️⃣ Activate Virtual Environment
isproject\Scripts\activate

4️⃣ Install Required Libraries
Create a requirements.txt file and add your libraries, then run:
pip install -r requirements.txt

🤖 Train the Machine Learning Model
Run the training script:
python model_training.py

🌐 Run The Web Application
Start the Flask server:
python app.py
Open your browser and go to:
http://127.0.0.1:5000/