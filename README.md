# 🏠 House Price Prediction – Machine Learning Project

### Predict Median House Values Using Machine Learning

## 📌 Project Overview

House Price Prediction is a Machine Learning application developed using Python and Scikit-learn to estimate median house values based on housing and demographic information.

The project uses the California Housing Dataset to analyze various factors such as median income, house age, average rooms, population, and geographical location to predict estimated house values.

A Linear Regression model is trained and integrated into an interactive Streamlit web application, allowing users to enter housing details and receive an estimated house value.

## 🎯 Project Objectives

- Develop a Machine Learning model for house price prediction.
- Understand and apply the complete Machine Learning workflow.
- Perform data preprocessing and exploratory data analysis.
- Train and evaluate a Linear Regression model.
- Build an interactive web application using Streamlit.
- Understand how housing features influence predicted property values.

## ✨ Key Features

- Machine Learning-based house price prediction.
- Interactive web application.
- Eight housing-related input features.
- Data preprocessing and feature scaling.
- Exploratory Data Analysis (EDA).
- Model performance evaluation.
- Automatic house value estimation in USD.
- Easy-to-use interface developed with Streamlit.

## 🛠️ Technologies Used

- Python
- Machine Learning
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Visual Studio Code

## 📁 Dataset Description

**Dataset:** California Housing Dataset

**Dataset Source:** Scikit-learn California Housing Dataset.

The dataset contains 20,640 records and eight input features.

| Dataset Information | Records |
|---|---:|
| Total Dataset | 20,640 |
| Training Dataset | 16,512 |
| Testing Dataset | 4,128 |
| Input Features | 8 |

### Dataset Features

| Feature | Description |
|---|---|
| MedInc | Median income |
| HouseAge | Median house age |
| AveRooms | Average rooms per household |
| AveBedrms | Average bedrooms per household |
| Population | District population |
| AveOccup | Average household occupancy |
| Latitude | Geographical latitude |
| Longitude | Geographical longitude |

**Target Variable:** MedHouseVal (median house value, measured in units of $100,000).

Dataset documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html

## 🤖 Machine Learning Methodology

1. Dataset collection
2. Data inspection and understanding
3. Data preprocessing
4. Exploratory Data Analysis
5. Training and testing split
6. Feature scaling
7. Linear Regression model training
8. Model evaluation
9. Model saving
10. Streamlit application development
11. Model integration and testing

## 📊 Model Performance

The Linear Regression model was evaluated using a separate testing dataset.

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.5332 |
| Mean Squared Error (MSE) | 0.5559 |
| Root Mean Squared Error (RMSE) | 0.7456 |
| R² Score | 0.5758 |

**Additional Information:**

- Training records: 16,512
- Testing records: 4,128
- Total records: 20,640

### 📈 Model Evaluation

The model achieved an R² score of approximately 57.58%, indicating that it explains about 57.58% of the variation in the test dataset.

The MAE and RMSE are measured in the original target units of $100,000. This corresponds to an MAE of approximately $53,320 and an RMSE of approximately $74,558.

The results represent a baseline Linear Regression model that can be improved through further experimentation.

## ⚙️ System Workflow

User Housing Details

↓

Data Preprocessing

↓

Feature Scaling

↓

Linear Regression Model

↓

Predicted Median House Value

↓

Display Result in Streamlit Application

## 💻 Application Overview

### 🏠 House Price Prediction

The application allows users to enter eight housing-related values:

- Median income
- Median house age
- Average rooms
- Average bedrooms
- District population
- Average household occupancy
- Latitude
- Longitude

After entering the details, users can click the **Predict House Value** button to receive an estimated median house value in USD.

**Important:** This application uses historical California housing data. It is an educational demonstration and is not designed for Indian property valuation or professional real estate appraisal.

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/mohammedaarezs95-ctrl/House-Price-Prediction-ML.git
```

### 2. Open the Project Folder

```bash
cd House-Price-Prediction-ML
```

### 3. Install Required Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Train the Machine Learning Model

```bash
python train_model.py
```

This generates the trained model and evaluation outputs.

### 5. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### 6. Open the Application

```text
http://localhost:8501
```

## 📂 Project Structure

```text
House-Price-Prediction-ML/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── house_price_model.joblib
│
├── Project_Report.pdf
├── Project_Presentation.pptx
│
├── outputs/
│   ├── metrics.json
│   └── EDA visualizations
│
└── screenshots/
    └── application screenshots
```

*Note: The trained model and output files are included in this repository. If they are missing after downloading the project, run the training script to generate them.*

## 📚 Model Training

The project uses the California Housing Dataset provided by Scikit-learn.

The dataset is loaded through the Scikit-learn dataset utility. The data is divided into training and testing sets using an 80:20 split.

A preprocessing pipeline uses median imputation and StandardScaler, followed by Linear Regression.

The trained model is saved using Joblib and integrated into the Streamlit application.

## ⚠️ Limitations

- The model uses historical California housing data.
- It is not suitable for estimating Indian property prices.
- Linear Regression may not capture complex relationships between housing features.
- The model provides estimates rather than guaranteed market prices.
- Prediction performance can be improved using more advanced algorithms and additional features.

## 🔮 Future Enhancements

- Compare multiple regression algorithms.
- Implement Random Forest and Gradient Boosting.
- Improve prediction accuracy.
- Include additional housing features.
- Develop interactive data visualizations.
- Deploy the application online.
- Explore datasets from different geographical regions.

## 🌍 Real-World Application

This project demonstrates how Machine Learning can be used to analyze housing information and estimate property values.

It provides practical experience in data preprocessing, exploratory data analysis, model training, performance evaluation, and application development.

## 🎓 Academic Project

**Project Title:** House Price Prediction

**Institution:** Yenepoya School of Engineering and Technology

**Project Type:** Machine Learning Final Project

**Domain:** Artificial Intelligence and Machine Learning

## 📝 Conclusion

The House Price Prediction project demonstrates the complete Machine Learning development process, from dataset collection and preprocessing to model training, evaluation, and application development.

By integrating a Linear Regression model with Streamlit, the project provides an interactive platform for estimating median house values using housing-related features.

It serves as a practical demonstration of applying Machine Learning techniques to a real-world prediction problem.

---

### 🏠 House Price Prediction

**Turning Housing Data into Meaningful Predictions.**
