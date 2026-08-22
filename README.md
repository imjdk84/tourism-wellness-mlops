# Tourism Wellness Package MLOps

A complete machine learning operations pipeline for predicting customer purchase likelihood for wellness tourism packages. This project demonstrates end-to-end MLOps practices including data validation, preparation, model training with hyperparameter tuning, experiment tracking, and an interactive web-based prediction interface.

## 🎯 Project Overview

This repository implements a production-ready ML pipeline that:
- **Validates** incoming tourism customer data against expected schema
- **Prepares** and cleans data for model training
- **Trains and tunes** a Random Forest classifier using GridSearchCV
- **Tracks experiments** with MLflow for reproducibility
- **Serves predictions** via an interactive Streamlit web application
- **Automates** the entire workflow using GitHub Actions CI/CD

### Target Problem
Predict whether a customer is likely to purchase a wellness tourism package based on their demographics, engagement metrics, and sales pitch details.

## 📁 Project Structure

```
tourism-wellness-mlops/
├── .github/
│   └── workflows/
│       └── pipeline.yml              # GitHub Actions CI/CD pipeline
├── master_folder/
│   ├── data/
│   │   ├── tourism.csv               # Raw customer dataset
│   │   └── processed/                # Train/test splits (generated)
│   ├── src/
│   │   ├── app.py                    # Streamlit prediction interface
│   │   ├── train.py                  # Model training & tuning with MLflow
│   │   ├── data_prep.py              # Data cleaning & train/test splitting
│   │   ├── data_validation.py        # Data schema validation & profiling
│   │   ├── model.joblib              # Trained model artifact
│   │   └── requirements.txt           # Python dependencies
│   └── requirements.txt               # Project dependencies
└── README.md                          # This file
```

## 🔧 Technology Stack

- **Data Processing**: pandas, scikit-learn
- **Model Training**: scikit-learn (Random Forest)
- **Hyperparameter Tuning**: GridSearchCV
- **Experiment Tracking**: MLflow
- **Web Interface**: Streamlit
- **Model Serialization**: joblib
- **CI/CD**: GitHub Actions
- **Python Version**: 3.11+

## 📋 Pipeline Components

### 1. Data Validation (`data_validation.py`)
- Verifies the raw dataset contains all expected columns
- Validates data types and identifies missing values
- Profiles data distribution and checks for duplicates
- Logs target variable distribution

**Expected Columns**: 20 features including customer demographics, engagement metrics, and purchase intent.

### 2. Data Preparation (`data_prep.py`)
- Drops unnecessary columns (CustomerID, index)
- Removes duplicate records
- Fixes categorical label inconsistencies:
  - "Fe Male" → "Female"
  - "Unmarried" → "Single"
- Strips whitespace from categorical features
- Imputes missing numeric values with median
- Performs stratified 80/20 train-test split
- Outputs: `train.csv` and `test.csv`

### 3. Model Training (`train.py`)
- Builds a preprocessing pipeline with:
  - **StandardScaler** for numeric features
  - **OneHotEncoder** for categorical features
- Trains a Random Forest classifier with balanced class weights
- **Hyperparameter Grid**:
  - `n_estimators`: [100, 200]
  - `max_depth`: [5, 10, None]
  - `min_samples_leaf`: [1, 5]
- Uses 3-fold cross-validation with F1-score optimization
- Logs all experiments and metrics to MLflow
- Evaluates on test set (F1-score, accuracy)
- Saves best model to `model.joblib`

### 4. Prediction Interface (`app.py`)
A Streamlit application that provides an interactive UI for making predictions:

**Input Fields**:
- **Customer Profile**: Age, gender, marital status, occupation, designation, monthly income
- **Engagement**: City tier, type of contact, passport status, car ownership
- **Travel Intent**: Number of persons, children, preferred star rating, annual trips
- **Sales Pitch**: Product pitched, pitch duration, follow-ups, satisfaction score

**Output**:
- Binary prediction (likely/unlikely to purchase)
- Purchase probability (if available)
- Input data visualization

**Usage**:
```bash
streamlit run master_folder/src/app.py
```

## 🚀 Getting Started

### Prerequisites
- Python 3.11 or higher
- pip or conda package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/imjdk84/tourism-wellness-mlops.git
cd tourism-wellness-mlops
```

2. Install dependencies:
```bash
pip install -r master_folder/requirements.txt
```

### Running Locally

#### Run the Complete Pipeline
```bash
# Data validation
python master_folder/src/data_validation.py

# Data preparation
python master_folder/src/data_prep.py

# Model training
python master_folder/src/train.py

# Launch web app
streamlit run master_folder/src/app.py
```

#### View MLflow Experiments
```bash
mlflow ui --backend-store-uri file:mlruns
```
Then navigate to `http://localhost:5000` to view training metrics and run comparisons.

## 🔄 CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/pipeline.yml`) automates the entire pipeline:

1. **Trigger**: On push to `main` branch or manual workflow dispatch
2. **register-dataset**: Validates data schema and integrity
3. **data-prep**: Cleans and splits data into train/test sets
4. **model-training**: Trains model, logs metrics, and commits trained model

Each job is independent and uploads artifacts for downstream consumption. The final trained model is automatically committed to the repository.

### Workflow Diagram
```
Push to main
    ↓
[register-dataset] - Validate data schema
    ↓
[data-prep] - Clean & split data
    ↓
[model-training] - Train & commit model
```

## 📊 Model Performance

The trained Random Forest model is evaluated using:
- **F1-Score**: Balances precision and recall (weighted by CV)
- **Accuracy**: Overall prediction correctness
- **Classification Report**: Per-class metrics (precision, recall, F1)

Best model hyperparameters and metrics are logged to MLflow for tracking and comparison.

## 🎓 Key Features

✅ **Data Quality Checks**: Comprehensive validation before training  
✅ **Reproducibility**: Fixed random seeds and stratified splits  
✅ **Experiment Tracking**: MLflow integration for all training runs  
✅ **Feature Engineering**: Automatic preprocessing with scikit-learn pipelines  
✅ **Hyperparameter Optimization**: GridSearchCV for tuning  
✅ **Model Persistence**: Joblib serialization for deployment  
✅ **Interactive UI**: Streamlit app for real-time predictions  
✅ **Automated ML Ops**: GitHub Actions CI/CD workflow  

## 📝 Data Features

| Feature | Type | Description |
|---------|------|-------------|
| Age | numeric | Customer age (18-100) |
| TypeofContact | categorical | Self Enquiry or Company Invited |
| CityTier | numeric | City tier level (1-3) |
| Occupation | categorical | Salaried, Business, Freelancer, etc. |
| Gender | categorical | Male or Female |
| MonthlyIncome | numeric | Monthly income in local currency |
| NumberOfPersonVisiting | numeric | Party size |
| NumberOfFollowups | numeric | Sales follow-up count |
| ProductPitched | categorical | Basic, Standard, Deluxe, Super Deluxe, King |
| PreferredPropertyStar | numeric | Preferred hotel rating (3-5) |
| MaritalStatus | categorical | Single, Married, Divorced |
| NumberOfTrips | numeric | Trips per year |
| Passport | binary | Has passport (0/1) |
| PitchSatisfactionScore | numeric | Satisfaction rating (1-5) |
| OwnCar | binary | Car ownership (0/1) |
| NumberOfChildrenVisiting | numeric | Children in party |
| Designation | categorical | Executive, Manager, VP, etc. |
| **ProdTaken** | **binary** | **Target: Package purchased (0/1)** |

## 🛠️ Development

### Adding New Features
1. Update `EXPECTED_COLUMNS` in `data_validation.py`
2. Handle preprocessing in `data_prep.py`
3. Add input field in `app.py`
4. Retrain model via `train.py`

### Updating Dependencies
```bash
pip install --upgrade <package-name>
pip freeze > master_folder/requirements.txt
```

### Debugging
- Check MLflow UI for training details: `mlflow ui --backend-store-uri file:mlruns`
- Review GitHub Actions logs in repository Actions tab
- Validate data with: `python master_folder/src/data_validation.py`

## 📄 License

This project is provided as-is for educational and commercial use.

## 👤 Author

**imjdk84**

For questions or suggestions, please open an issue in the repository.

---

**Last Updated**: August 2026
