# Indian House Rent Prediction Using Machine Learning

## Project Overview
This project predicts house rental prices in Indian cities using Machine Learning regression techniques. It uses property details such as BHK, size, bathrooms, floor information, city, furnishing status, and other listing features.

## Dataset
- **Dataset:** House Rent Dataset
- **Records:** 4,746
- **Original Features:** 12
- **Target Variable:** Rent
- **Target Type:** Continuous numerical value

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Workflow
1. Data Loading and Understanding
2. Data Quality Checking
3. Exploratory Data Analysis (EDA)
4. Data Visualization
5. Data Preprocessing
6. Categorical Feature Encoding
7. Feature Scaling
8. Train-Test Splitting
9. Model Building
10. Model Evaluation
11. Feature Importance Analysis

## Machine Learning Models
- Linear Regression with Log Transformation
- Random Forest Regression

## Model Performance

| Metric | Log Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 11,310.46 | 10,479.51 |
| RMSE | 31,543.27 | 33,037.58 |
| R² Score | 75.03% | 72.61% |

**Selected Model:** Log-Transformed Linear Regression

It achieved the higher R² score and lower RMSE among the two evaluated models.

## Important Features
According to Random Forest feature importance:
- Point of Contact
- Bathroom
- Size
- City
- Total Floors
- BHK

## Project Limitations
- Area Locality was excluded from the baseline model because it contains many unique categories.
- Extreme rental values affect prediction accuracy.
- The dataset contains historical rental listings, so predictions may not represent current market prices.

## Conclusion
This project demonstrates how Machine Learning regression algorithms can estimate house rental prices using property-related features. The log-transformed Linear Regression model achieved an R² score of approximately 75.03%.

## Project Structure
```text
House_Rent_Prediction/
│
├── House_Rent_Dataset.csv
├── price_prediction.ipynb
├── README.md
└── Dataset Glossary.txt
```

## Author
**Esai Kaviya S**

Machine Learning Project