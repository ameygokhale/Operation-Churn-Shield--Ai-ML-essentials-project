# Operation Churn Shield: End-to-End AI Case Study

**Domain:** Telecom / Customer Analytics  
**Tech Stack:** Python, Scikit-Learn, Pandas, Seaborn

## Project Overview
"Operation Churn Shield" is a comprehensive Machine Learning pipeline designed to address customer retention challenges in the telecommunications industry. Using the [Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), this project simulates a real-world business scenario where the goal is to:
1.  **Forecast Revenue:** Predict customer lifetime value using Regression.
2.  **Predict Churn:** Identify at-risk customers using Classification.
3.  **Segment Users:** Discover hidden customer groups using Unsupervised Learning.

This project was built to demonstrate proficiency in the full ML lifecycle, from data cleaning to model optimization.

---

## Key Features & Syllabus Mapping

This project implements the following core concepts:

* **Foundations:** Data cleaning, handling missing values, and EDA (Exploratory Data Analysis).
* **Supervised Learning (Regression):** Linear Regression, Ridge, and Lasso to predict `TotalCharges`.
* **Supervised Learning (Classification):** Logistic Regression, Decision Trees, and k-NN to predict `Churn`.
* **Unsupervised Learning:** K-Means Clustering, PCA (Dimensionality Reduction), and Hierarchical Clustering/Dendrograms.
* **Model Optimization:** Hyperparameter tuning using Grid Search and evaluation via Confusion Matrix & Cross-Validation.

---

##  Project Architecture

The project is divided into 5 distinct phases:

### Phase 1: Data Intelligence
* **Goal:** Ingest and clean raw data.
* **Action:** Handled null values in `TotalCharges`, performed One-Hot Encoding on categorical features, and visualized churn distributions.

### Phase 2: Revenue Prediction (Regression)
* **Goal:** Estimate customer value.
* **Model:** Linear Regression ($R^2 \approx 0.99$).
* **Insight:** Regularization (Ridge/Lasso) confirmed the model was stable and not overfitting.

### Phase 3: Stopping the Bleeding (Classification)
* **Goal:** Predict who will leave.
* **Models:** Logistic Regression vs. Decision Tree vs. k-NN.
* **Winner:** **Logistic Regression** (~80% Accuracy).

### Phase 4: The Hidden Tribes (Clustering)
* **Goal:** Customer Segmentation.
* **Technique:** Used PCA to reduce dimensions to 2D, then applied K-Means to find 3 distinct customer "Tribes" (e.g., Young/Restless vs. Premium Loyalists).

### Phase 5: Optimization
* **Goal:** Improve model reliability.
* **Technique:** Used **GridSearchCV** to optimize Decision Tree depth and **Cross-Validation** to ensure consistent performance across data splits.

---

## Installation & Usage

1. **Prerequisites:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn