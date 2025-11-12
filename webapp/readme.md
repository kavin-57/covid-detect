COVID-19 Detection using Chest X-Ray Images

This project uses a deep learning model to detect **COVID-19**, **Viral Pneumonia**, and **Normal** cases from chest X-ray images.  

It includes a Streamlit-based web app for interactive image upload and prediction.

🧠 Model Overview
- Built using **TensorFlow / Keras**.
- Trained on chest X-ray datasets with three classes:
  - COVID-19  
  - Viral Pneumonia  
  - Normal

Dataset used:  
**[COVID-19 Radiography Database on Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database/data)**  

⚙️ Project Structure
covid-detect/
│
├── models/ # Saved trained models (.keras or .h5)
├── src/ # Source scripts (training, preprocessing, etc.)
├── webapp/ # Streamlit app for predictions
│ └── app.py
├── requirements.txt # Python dependencies
├── .gitignore
└── README.md

🚀 How to Run

1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate
2. Install dependencies
pip install -r requirements.txt
3. Run the Streamlit app
cd webapp
streamlit run app.py

🩺 Usage
Upload a chest X-ray image in the app interface.

The model will display the predicted class:
COVID-19, Viral Pneumonia, or Normal.

📂 Model Info
Model file: models/covid_classifier.keras

Input image size: 299x299 pixels

Developed and tested with TensorFlow 2.x

🧾 License
This project is released for educational and research purposes only.
