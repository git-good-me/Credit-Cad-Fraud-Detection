# Credit Card Fraud Detection using Scikit-Learn and Snap ML

## Project Overview
This project focuses on building and evaluating classification models to detect fraudulent credit card transactions. We model the problem as a binary classification task where a transaction is either fraudulent (class 1) or legitimate (class 0). The dataset is highly imbalanced, with a very small percentage of transactions being fraudulent. This notebook demonstrates how to address this imbalance and compares the performance of Decision Tree and Support Vector Machine (SVM) models using both the standard Scikit-Learn library and the high-performance Snap ML library.

## Table of Contents
Introduction

Dataset Analysis

Dataset Preprocessing

Model Building & Evaluation (Decision Trees)

Model Building & Evaluation (Support Vector Machines)

## 1. Introduction
In this analysis, we use a real-world dataset of credit card transactions made by European cardholders. The dataset is highly imbalanced, with only 0.172% of transactions being fraudulent. Our goal is to train models that can accurately identify these fraudulent transactions.

## 2. Dataset Analysis
The dataset, which we have inflated 10 times to simulate a larger scale, contains 2,848,070 observations and 31 variables. The Class variable is our target, indicating whether a transaction is fraudulent. This pie chart visually represents the class imbalance in our dataset. The negative class (legitimate transactions) makes up 99.828% of the data, while the positive class (fraudulent transactions) makes up a tiny fraction.

![Target Variable Value Counts](classification_tree_svm_files/classification_tree_svm_21_0.png)

### Transaction Amount Distribution
We also analyzed the distribution of transaction amounts. A histogram shows the frequency of different transaction values. The transaction amounts range from a minimum of 0 to a maximum of 25,691.16. The 90th percentile of transaction amounts is 144.0, which means 90% of transactions are for an amount less than or equal to this value.

![Target Variable Value Counts](classification_tree_svm_files/classification_tree_svm_25_0.png)

## 3. Dataset Preprocessing
To prepare the data for our models, we performed several preprocessing steps:

We used StandardScaler to standardize the features by removing the mean and scaling to unit variance.

We then applied L1 normalization to the feature matrix X.

The final feature matrix X has a shape of (2848070, 29), and the labels vector y has a shape of (2848070,).

## 4. Model Building & Evaluation (Decision Trees)
To handle the class imbalance, we used compute_sample_weight to weigh the minority class more heavily during training. We then trained and evaluated a Decision Tree Classifier using both Scikit-Learn and Snap ML.

Scikit-Learn Training Time: 0.076s

Snap ML Training Time: 0.010s

The Snap ML model was approximately 7.60x faster than the Scikit-Learn model. Both models achieved excellent performance, with a ROC-AUC score of 0.954 on the test set.

## 5. Model Building & Evaluation (Support Vector Machines)
We repeated the process with a Support Vector Machine (SVM) model, again using class_weight='balanced' to handle the dataset's imbalance.

Scikit-Learn Training Time: 16.63s

Snap ML Training Time: 1.97s

The Snap ML model was significantly faster, with a speedup of approximately 8.44x compared to Scikit-Learn. Both models showed strong performance with a ROC-AUC score of 0.984 on the test set.

We also evaluated the models using the hinge loss metric:

Scikit-Learn Hinge Loss: 0.231

Snap ML Hinge Loss: 0.231

Both models produced identical hinge loss scores, further demonstrating the quality and compatibility of the Snap ML library with standard Scikit-Learn metrics.