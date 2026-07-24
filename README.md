Second-Hand Car Price Prediction Model
1. Project Title
Second-Hand Car Price Prediction Model

2. Project Description
This project aims to develop a machine learning model to accurately predict the selling price of second-hand cars based on various features such as car make, model, year, mileage, fuel type, and transmission. The goal is to provide a robust predictive tool that can assist both buyers and sellers in estimating fair market values.

3. Problem Statement
The used car market is characterized by asymmetric information, making it challenging for individuals to determine a fair selling or buying price. This project addresses this problem by building a data-driven model to predict car prices, thereby increasing transparency and efficiency in the market.

4. Objectives
To preprocess and clean a dataset of used car listings.
To perform Exploratory Data Analysis (EDA) to understand data distributions and relationships.
To engineer relevant features for model training.
To train and evaluate a Linear Regression model as a baseline.
To train and evaluate an advanced model (Random Forest Regressor) and compare its performance.
To select the best-performing model and save it for future use.
5. Dataset Information
Dataset Name: Used Car Dataset (CAR DETAILS FROM CAR DEKHO.csv)
Source: Kaggle
Number of Rows:
Initial: 15,411
After Cleaning: 15,404
Number of Columns:
Initial: 14
After Cleaning (excluding Unnamed: 0): 13
Number of Features:
Original: 12 (excluding Unnamed: 0 and selling_price)
After Preprocessing: 168
Number of Input Variables: 168 (after one-hot encoding and scaling)
Target Variable: selling_price (numerical)
Data Types: Mix of numerical (int64, float64) and categorical (object).
6. Technologies Used
Python
Pandas (for data manipulation and analysis)
NumPy (for numerical operations)
Scikit-learn (for machine learning models and preprocessing)
Matplotlib (for data visualization)
Seaborn (for enhanced data visualization)
google.colab.files (for file management in Colab)
pickle (for model serialization)
7. Project Workflow
Data Loading: Load the CSV dataset into a Pandas DataFrame.
Exploratory Data Analysis (EDA): Understand data characteristics, distributions, and relationships.
Data Cleaning: Handle erroneous entries and outliers.
Feature Engineering: Create numerical and categorical feature sets, apply scaling and encoding.
Train-Test Split: Divide the dataset into training and testing subsets.
Model Training: Train Linear Regression (baseline) and Random Forest Regressor models.
Model Evaluation: Assess model performance using various metrics and cross-validation.
Model Comparison: Identify the best-performing model.
Model Saving: Persist the best model and preprocessor for deployment.
8. Exploratory Data Analysis (EDA)
Dataset Overview: Examined dataset shape (15411 rows, 14 columns) and data types. Confirmed no initial missing values.
Missing Values: No explicit NaN values found.
Duplicate Values: No duplicate rows were identified.
Data Types: int64, float64 for numerical features; object for categorical features.
Summary Statistics: df.describe() revealed wide ranges and potential outliers in km_driven and selling_price.
Correlation Analysis: A heatmap showed strong positive correlations between max_power, engine and selling_price, and moderate negative correlations for vehicle_age and km_driven. The Unnamed: 0 column showed a spurious correlation with selling_price.
Data Visualization:
selling_price distribution was right-skewed.
Scatter plots confirmed relationships between numerical features and selling_price.
Box plots showed selling_price distribution across different seller_type, fuel_type, and transmission_type categories.
Outlier Analysis: Detected and visualized extreme outliers in km_driven and selling_price using box plots.
9. Data Preprocessing
Handling Missing Values: No NaN values, but 5 rows with vehicle_age = 0 and 2 rows with seats = 0 were removed as erroneous entries.
Removing Duplicates: No duplicates were found.
Encoding Categorical Data: OneHotEncoder was applied to brand, model, seller_type, fuel_type, and transmission_type using ColumnTransformer.
Feature Scaling: StandardScaler was applied to numerical features (vehicle_age, km_driven, mileage, engine, max_power, seats) using ColumnTransformer.
Feature Selection:
The Unnamed: 0 column was dropped due to irrelevance.
The car_name column was removed during feature engineering to reduce high cardinality and redundancy with brand and model, resulting in 168 processed features.
Outlier Treatment: Extreme outliers in km_driven and selling_price were capped at the 99th percentile to mitigate their influence.
10. Model Building
Algorithm Used:
Baseline: Linear Regression (sklearn.linear_model.LinearRegression)
Improved Model: Random Forest Regressor (sklearn.ensemble.RandomForestRegressor)
Input Features: 168 preprocessed features (X_processed_df).
Output Variable: selling_price (y).
Train-Test Split: The data was split into an 80% training set and a 20% testing set.
Random State: random_state=42 was used for reproducibility.
Model Training: Both models were trained on X_train and y_train.
11. Model Evaluation
Linear Regression (Baseline)
MAE: 149,447.31
MSE: 66,502,902,655.09
RMSE: 257,881.57
R² Score: 0.87
Random Forest Regressor
MAE: 85,194.26
MSE: 21,650,650,912.10
RMSE: 147,141.60
R² Score: 0.96
Cross-Validation (for Linear Regression)
Mean R-squared: 0.85 (Std Dev: 0.01)
Mean MAE: 153,609.07 (Std Dev: 3,082.00)
Mean MSE: 73,533,735,316.05 (Std Dev: 4,807,938,467.48)
Mean RMSE: 271,024.77 (Std Dev: 8,905.44)
12. Model Performance
The Random Forest Regressor significantly outperformed the Linear Regression model, achieving an R-squared score of 0.96 on the test set, compared to 0.87 for Linear Regression. This indicates that the Random Forest model explains 96% of the variance in second-hand car selling prices and is our chosen best model.

13. Model Saving
The best-performing model, the RandomForestRegressor (rf_model), along with the preprocessor pipeline and the all_feature_names list, have been saved as pickle (.pkl) files for future deployment and consistent inference. The files are:

random_forest_model.pkl
preprocessor.pkl
feature_names.pkl
14. Project Structure
.  
├── cardekho_dataset.csv
├── random_forest_model.pkl
├── preprocessor.pkl
├── feature_names.pkl
└── README.md
15. Installation
To set up the project environment, ensure you have Python installed and then install the necessary libraries:

pip install pandas numpy scikit-learn matplotlib seaborn
16. How to Run the Project
Download the Notebook and Data: Obtain the Jupyter/Colab notebook (.ipynb) and the cardekho_dataset.csv file.
Load Data: Run the cells to load the cardekho_dataset.csv into a Pandas DataFrame.
Execute Preprocessing and Training: Run all the cells in the notebook sequentially to perform EDA, data cleaning, feature engineering, model training, and evaluation.
Load Saved Model for Inference (Example):
import pandas as pd
import pickle

# Load the saved model, preprocessor, and feature names
with open('random_forest_model.pkl', 'rb') as f:
    loaded_rf_model = pickle.load(f)
with open('preprocessor.pkl', 'rb') as f:
    loaded_preprocessor = pickle.load(f)
with open('feature_names.pkl', 'rb') as f:
    loaded_feature_names = pickle.load(f)

# Example of new data (replace with your actual new car data)
new_car_data = pd.DataFrame([{
    'brand': 'Maruti', 'model': 'Alto', 'vehicle_age': 5, 'km_driven': 50000,
    'seller_type': 'Individual', 'fuel_type': 'Petrol', 'transmission_type': 'Manual',
    'mileage': 20.0, 'engine': 800, 'max_power': 47.0, 'seats': 5
}])

# Preprocess the new data using the loaded preprocessor
new_car_processed = loaded_preprocessor.transform(new_car_data)
new_car_processed_df = pd.DataFrame(new_car_processed, columns=loaded_feature_names)

# Make prediction
predicted_price = loaded_rf_model.predict(new_car_processed_df)
print(f"Predicted selling price: {predicted_price[0]:.2f}")
17. Required Libraries
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib (or pickle)
18. Future Improvements
Hyperparameter Tuning: Optimize RandomForestRegressor (or other models) using techniques like GridSearchCV or RandomizedSearchCV for potentially even better performance.
Feature Importance Analysis: Utilize the Random Forest's feature importance to identify the most influential factors in car pricing.
Deployment: Develop a web application or API to host the model for real-time predictions.
Explore Other Models: Investigate other advanced regression models (e.g., XGBoost, LightGBM, CatBoost) to benchmark performance.
Error Analysis: Conduct a deeper analysis of model errors to identify specific scenarios where the model performs poorly.
Data Augmentation: Incorporate more features if available (e.g., car color, previous accidents, service history).
Regular Model Retraining: Implement a strategy to periodically retrain the model with fresh data to maintain its accuracy and relevance.
19. Conclusion
This project successfully developed a highly accurate Random Forest Regressor model for predicting second-hand car prices, achieving an R-squared of 0.96. The comprehensive workflow, from data cleaning and feature engineering to robust model evaluation, ensures a reliable and deployable solution.

## 20. Model Input Features and Categories
The model requires 11 original features as input to make a prediction. These are categorized into Numerical and Categorical types:

### Categorical Inputs (Text/String)
These features are encoded using `OneHotEncoder` during preprocessing:
*   **`brand`**: The make/brand of the car (e.g., 'Maruti', 'Hyundai', 'Honda').
*   **`model`**: The specific model of the car (e.g., 'Alto', 'Swift', 'City').
*   **`seller_type`**: The type of seller (e.g., 'Individual', 'Dealer').
*   **`fuel_type`**: The type of fuel used (e.g., 'Petrol', 'Diesel', 'CNG').
*   **`transmission_type`**: The gear transmission type (e.g., 'Manual', 'Automatic').

### Numerical Inputs (Numeric/Float/Int)
These features are scaled using `StandardScaler` during preprocessing:
*   **`vehicle_age`**: The age of the car in years (e.g., 5).
*   **`km_driven`**: Total kilometers the car has been driven (e.g., 50000).
*   **`mileage`**: Fuel efficiency of the car in kmpl (e.g., 20.0).
*   **`engine`**: Engine capacity in cc (e.g., 800).
*   **`max_power`**: Maximum power generated by the engine in bhp (e.g., 47.0).
*   **`seats`**: Number of seats in the car (e.g., 5).