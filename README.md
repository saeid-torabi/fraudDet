# 🕵️‍♂️ Fraud Detection with Machine Learning (IEEE-CIS Kaggle Dataset)

## 📌 Project Overview
This project builds a **fraud detection system** using the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/c/ieee-fraud-detection).  
The objective is to identify fraudulent online transactions using machine learning.  

Fraud detection is a classic **imbalanced classification** problem — where catching fraud (minority class) is critical, even at the cost of more false positives.

---

## ⚙️ Approach

### 1. Data Preprocessing
- Handled missing values:
  - **Continuous features** → mean/median imputation  
  - **Categorical features** → `"missing"` placeholder  
  - For tree-based models, some NaNs filled with `-999`  
- Converted categorical features to `category` dtype for LightGBM.  
- Combined transaction and identity datasets.  

### 2. Feature Engineering (some more might be added later)
- **Card frequency features**: transaction counts per `card1`, `card5`, `card6`  
- **Email domain grouping**: simplified into providers (`google`, `yahoo`, `apple`, etc.)  
- **Transaction amount patterns**: decimals, cents, log transforms  
- **Categorical frequency encoding**  
- **PCA on V-variables**: reduced 339 anonymized `V` features → 50 principal components

### 3. Model Training
- **LightGBM Classifier** with class balancing (`scale_pos_weight`)  
- **Optuna hyperparameter tuning**: optimized `learning_rate`, `n_estimators`, `num_leaves`, `max_depth`, regularization (`reg_alpha`, `reg_lambda`), subsampling, etc.  
- Parallelized training with `n_jobs=-1`  

### 4. Evaluation
- Metrics: **ROC AUC**, precision, recall, F1-score, confusion matrix  
- **Precision-Recall curve** to tune thresholds (for fraud detection recall is more important even for the cost of losing presicion)
- Threshold search to maximize F1 / recall  

---

## 📊 Results
- **ROC AUC (test set)**: ~0.96  
- **Fraud recall**: ~76%  
- **Fraud precision**: ~67%  
- Overfitting reduced significantly after PCA + regularization + class weighting  

⚠️ Note: ~24% of frauds still undetected → opportunities for improvement  

---

## 📈 Key Learnings
- Handling **imbalanced data** is crucial (class weights, threshold tuning)  
- **PCA** helps compress correlated anonymized variables (`V1`–`V339`)  
- **Optuna** automates efficient hyperparameter tuning  
- **Precision-Recall tradeoff** is more useful than accuracy in fraud detection  

---

## 📂 Repository Structure
fraud-detection/
│── fraud_detection.ipynb   # Jupyter notebook with pipeline
│── data/                   # Dataset (not included, available via Kaggle)
│── README.md               # Project documentation

---

## 📚 Dataset
- **Source**: [Kaggle – IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)  
- **Size**: ~590k transactions (train), ~500k (test)  
- **Features**: 434 (transaction metadata, identity features, and anonymized variables V1–V339)  

---

## 👤 Author
- **Saeid Torabi**  
- 🎓 Master’s in Business Administration specializing in Finance & Accounting, with passion for Machine Learning & Data Science  
- 💼 Open to roles in **Financial Analysis, Data Science, Risk Analytics, Fraud Detection, FinTech**  

---

## ⚠️ Disclaimer
This project is for **educational purposes** and uses a Kaggle dataset.  
It is not intended for direct use in production fraud detection systems.