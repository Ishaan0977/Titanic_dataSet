# Titanic Survival Prediction using an Industry-Style ML Pipeline

This project implements a **supervised classification pipeline** on the Titanic dataset.  
The goal is to follow a **real-world machine learning workflow**, starting from simple models and progressively increasing complexity based on validation results.

---

## Problem Statement

Given passenger attributes such as:

- Passenger class  
- Sex  
- Age  
- Number of siblings/spouses  
- Number of parents/children  
- Port of embarkation  

The task is to **predict passenger survival** while ensuring that model complexity is increased **only when simpler models are insufficient**.

---

## Learning Approach

The project follows a step-by-step machine learning pipeline:

- **Logistic Regression** used as a baseline to verify that the problem is solvable and the dataset contains meaningful predictive signal  
- **Decision Tree** trained to capture non-linear patterns and analyze bias-variance behavior, which revealed overfitting  
- **Cross-Validation** applied to compare models reliably instead of relying on a single train-test split  
- **GridSearchCV** used to systematically tune hyperparameters and select optimal model configurations  
- **Random Forest (Bagging)** implemented to reduce variance and improve generalization  
- **Gradient Boosting (Boosting)** implemented to reduce bias and improve overall predictive performance  

---

## Evaluation Strategy

Models were evaluated using:

- **Accuracy** for overall performance comparison  
- **ROC-AUC** to measure class separability  
- **Precision-Recall AUC** to evaluate performance on the positive class  

---

## What this project demonstrates

- Why starting with simpler models is critical before using ensembles  
- How bias-variance tradeoff influences model choice  
- Why cross-validation is essential for reliable model selection  
- How hyperparameter tuning improves generalization  
- When to use bagging versus boosting  

---

## Outcome

After applying hyperparameter tuning and ensemble methods, the final models (**Random Forest** and **Gradient Boosting**) achieved **~86% accuracy**, with significantly better generalization compared to single-tree models.

---

Author: Ishaan Sharma

