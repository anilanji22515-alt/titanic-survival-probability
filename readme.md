Titanic Survival Probability Predictor 🚢

📌 Project Overview

The Titanic Survival Probability Predictor is a Machine Learning web application that estimates the probability of a passenger surviving the Titanic disaster.

Users can enter passenger details and receive a survival prediction with visual explanations.

🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Logistic Regression
- Streamlit
- Matplotlib
- Joblib

📊 Input Features

The application uses four input features:

1. Passenger Class (Pclass)
2. Age
3. Fare
4. Gender (Sex)

🤖 Machine Learning Model

We use Logistic Regression, a classification algorithm, to predict whether a passenger survived or did not survive.

The model provides:

- Survival probability
- Predicted outcome
- Feature impact visualizations

✨ Project Features

- Interactive Streamlit web application
- Titanic-themed user interface
- Survival probability prediction
- Feature impact charts
- Overall feature importance visualization
- Sound effects for user interactions

🚀 Live Application

"Click here to open the Titanic Survival Predictor" (https://titanic-survival-probability-g3v0.onrender.com/)

📁 Project Structure

titanic-survival-probability/
│
├── app.py
├── train_model.py
├── titanic_logistic_model.pkl
├── preprocessed_titanic.csv
├── model_metrics.json
├── metrics_visualization.ipynb
├── sound_effects.py
├── requirements.txt
├── PROJECT_DOCUMENTATION.txt
├── titanic.pptx
│
└── assets/
    └── titanic_bg.jpg

📈 Model Evaluation

The model is evaluated using:

- Accuracy
- Classification Report
- ROC-AUC Score

🔮 Future Improvements

- Try additional Machine Learning algorithms.
- Improve prediction performance.
- Add more passenger features.
- Improve the user interface.

🎯 Conclusion

This project demonstrates how Machine Learning can be integrated with a web application to predict Titanic passenger survival probability through an interactive interface.

📌 Project Information

- Project Name: Titanic Survival Probability Predictor
- Project Type: Machine Learning
- Programming Language: Python
- Model: Logistic Regression
- Frontend: Streamlit
- Visualization: Matplotlib
- Model Saving: Joblib
