# BioKey System

BioKey System is a Python desktop security app using mouse-behavior biometrics, machine learning, XAMPP MySQL, and Telegram alerts to verify users, detect intruders, log suspicious activity, capture evidence, and support TAC-based security actions.

## Main Features

- User registration and login
- Mouse-behavior biometric verification
- AI-based intruder detection
- XAMPP MySQL database storage
- Telegram alerts and TAC verification
- Webcam evidence capture
- AI result report and graph generation

## Run

Install dependencies:

```powershell
pip install -r requirements.txt
```

Start XAMPP MySQL, import `biokey_db.sql` into a database named `biokey_db`, create a `.env` file based on `.env.example`, then run:

```powershell
python BioKey_Main.py
```
