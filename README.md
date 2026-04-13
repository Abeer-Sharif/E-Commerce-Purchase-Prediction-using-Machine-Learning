# 🛒 E-Commerce Purchase Prediction using Machine Learning

## 📖 Description

This project focuses on predicting whether a visitor will make a purchase on an e-commerce website based on their browsing session behavior. The dataset contains user interaction data such as page visits, time spent on different types of pages, and engagement metrics.

The dataset is **imbalanced**, with significantly fewer purchase instances compared to non-purchase sessions. To address this, model performance is evaluated using the **F1-score**, ensuring a balance between precision and recall.

---

## 📊 Dataset Description

* **Total samples:** 12,330 user sessions
* **Target variable:** `Revenue` (1 = Purchase, 0 = No Purchase)
* **Feature types:**

  * Numerical: Page durations, rates, values
  * Categorical: Month, visitor type, browser, region
  * Behavioral: Product-related activity, bounce rate, exit rate

---

## 🔍 Exploratory Data Analysis (EDA)

* Identified **class imbalance** in the target variable
* Analyzed feature distributions and user behavior patterns
* Observed that features like **PageValues** and **ProductRelated_Duration** strongly influence purchase decisions

---

## ⚙️ Data Preprocessing

* Handled missing values using **SimpleImputer**
* Encoded categorical variables using **OneHotEncoder**
* Scaled numerical features using **StandardScaler**
* Built a preprocessing pipeline using **ColumnTransformer**

---

## 🌳 Model 1: Decision Tree Classifier

* Used **DecisionTreeClassifier** with hyperparameter tuning
* Applied **GridSearchCV (cv=5)** for optimization
* Implemented **cost-complexity pruning (ccp_alpha)**

### 🔧 Best Parameters:

* `max_depth = 4`
* `min_samples_leaf = 5`
* `ccp_alpha = 0.01`

### 📈 Performance:

* **F1 Score:** ~0.62

---

## 🚀 Model 2: XGBoost Classifier (Advanced)

* Implemented **XGBoost** for improved performance
* Handled class imbalance using `scale_pos_weight`

### 📈 Performance:

* **F1 Score:** ~0.66

---

## 📊 Evaluation Metrics

* **F1-score** used due to class imbalance
* Confusion Matrix used to analyze classification errors
* Precision-Recall tradeoff evaluated

---

## 📉 Key Insights

* The model performs well on majority class (non-purchase)
* Lower recall for purchase class indicates missed potential buyers
* Features like **PageValues**, **ProductRelated activity**, and **session duration** are strong predictors

---

## 📦 Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* XGBoost
* Matplotlib, Seaborn

---

## 📁 Project Structure

```
ecommerce-purchase-prediction/
│
├── data
├── notebook
├── README.md
```

---

## 🎯 Conclusion

A Decision Tree model with pruning achieved an F1-score of ~0.62, exceeding the required benchmark. An advanced XGBoost model further improved performance to ~0.66, demonstrating the effectiveness of ensemble methods on imbalanced tabular data.

---

## 🚀 Future Work

* Improve recall for minority class
* Experiment with advanced ensemble techniques
* Deploy model using a web interface

---
