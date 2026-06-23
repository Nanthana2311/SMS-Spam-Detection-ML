# SMS-Spam-Detection-ML
SMS Spam Detection using Python, NLTK, TF-IDF, Naive Bayes, Logistic Regression, and Random Forest with 97.94% accuracy.

# Project Overview

This project classifies SMS messages as Spam or Ham (Not Spam) using Machine Learning techniques.

# How to Run

1. Clone the repository
2. Install dependencies

pip install -r requirements.txt

3. Run

python spam_classifier.py


# Features

* Text preprocessing using NLTK
* TF-IDF Vectorization
* Feature Engineering
* Multiple ML Models:

  * Naive Bayes
  * Logistic Regression
  * Random Forest
* Model Comparison
* Spam Prediction on New Messages

# Dataset

SMS Spam Collection Dataset containing labeled SMS messages.

# Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* NLTK
* SciPy

# Results

| Model               | Accuracy |
| ------------------- | -------- |
| Naive Bayes         | 90.76%   |
| Logistic Regression | 96.95%   |
| Random Forest       | 97.94%   |

Best Model: Random Forest (97.94%)

# Sample Prediction

Input:
"FREE iPhone! Click here to claim your prize!"

Output:
SPAM
