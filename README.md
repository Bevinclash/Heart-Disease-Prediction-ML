# Heart Disease Prediction Using Machine Learning

## Project Overview

This project focuses on analyzing patient health data and developing machine learning models to predict the presence of heart disease. It uses exploratory data analysis, data preprocessing, feature analysis, and multiple classification algorithms to identify patterns associated with heart disease.

The objective is to demonstrate how machine learning techniques can support cardiovascular risk assessment and contribute to early detection research.

## Objectives

- Perform Exploratory Data Analysis (EDA) to understand patient health data.
- Identify patterns and relationships between clinical features and heart disease.
- Preprocess numerical and categorical variables for machine learning.
- Build and evaluate multiple classification models.
- Compare model performance using appropriate evaluation metrics.
- Identify the best-performing candidate model using cross-validation.
- Provide recommendations for hospitals to support heart disease prevention and early detection.

## Dataset Description

The dataset contains 180 patient records with 13 predictor features and one target variable.

**Target variable:** `heart_disease_present`

- `0` – No Heart Disease
- `1` – Heart Disease

**Key features include:**
- Age
- Sex
- Resting Blood Pressure
- Serum Cholesterol
- Chest Pain Type
- Maximum Heart Rate Achieved
- Exercise-Induced Angina
- Number of Major Vessels
- Thalassemia Test Results
- Resting ECG Results
- ST Segment Slope
- Fasting Blood Sugar
- ST Depression (Oldpeak)

## Technologies and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Data Preprocessing

- Merged patient feature and target datasets using `patient_id`.
- Checked for missing values and duplicate records.
- Performed exploratory data analysis and outlier investigation.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used stratified train-test splitting to preserve target class proportions.
- Implemented preprocessing and classification within Scikit-learn pipelines.

## Machine Learning Algorithms

Six classification algorithms were developed and evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. Support Vector Machine (SVM)
6. Gradient Boosting

## Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Classification Report
- 5-Fold Stratified Cross-Validation

### Cross-Validation Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 85.6% | 86.6% | 81.2% | 0.834 | 0.885 |
| SVM | 81.7% | 81.3% | 78.8% | 0.794 | 0.894 |
| KNN | 80.6% | 79.0% | 77.5% | 0.779 | 0.871 |
| Random Forest | 81.1% | 82.1% | 73.8% | 0.774 | 0.897 |
| Gradient Boosting | 76.7% | 74.9% | 75.0% | 0.741 | 0.845 |
| Decision Tree | 75.0% | 74.1% | 68.8% | 0.709 | 0.744 |

## Best Model

**Logistic Regression** was selected as the preferred candidate model based on its overall 5-fold cross-validation performance.

- Cross-validation Accuracy: 85.6%
- Cross-validation Precision: 86.6%
- Cross-validation Recall: 81.2%
- Cross-validation F1-score: 0.834
- Accuracy Standard Deviation: 0.048

Although SVM achieved 91.7% accuracy on the original test set, Logistic Regression demonstrated stronger average performance across the five validation folds.

## Model Deployment Readiness

The final Logistic Regression pipeline, including preprocessing, was trained using the complete dataset and saved using Joblib as:

`heart_disease_prediction_model.pkl`

A reusable prediction function was also developed to generate class predictions and probability estimates for sample patient records.

## Hospital Recommendations

- Encourage routine cardiovascular health screening.
- Monitor relevant indicators such as blood pressure and cholesterol.
- Promote healthy eating, physical activity, and smoking cessation.
- Improve patient awareness of potential cardiovascular warning symptoms.
- Explore validated machine learning systems as clinical decision-support tools.
- Ensure clinical validation before any real-world implementation.

## Challenges and Limitations

- Limited dataset size of 180 patient records.
- Model performance varied between the original test split and cross-validation.
- Potential overfitting in tree-based algorithms.
- Categorical feature encoding requires careful interpretation.
- Lack of independent external validation.
- Model predictions cannot replace professional medical assessment.

## Repository Structure

```text
Heart-Disease-Prediction/
│
├── PRCP-1016_Heart_Disease_Prediction.ipynb
├── heart_disease_prediction_model.pkl
├── values.csv
├── labels.csv
├── README.md
└── requirements.txt
```

## Future Improvements

- Evaluate models using larger and more diverse datasets.
- Perform hyperparameter tuning.
- Explore advanced ensemble algorithms.
- Conduct external validation.
- Develop an interactive prediction interface using Streamlit or Flask.
- Investigate model explainability techniques.

## Disclaimer

This project is developed for educational and research purposes only. The model has not been clinically validated and must not be used for medical diagnosis, treatment decisions, or emergency assessment.

## Author

**Antony Bevin**

Machine Learning | Artificial Intelligence | Data Science

