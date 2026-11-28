# Vehicle Silhouette Classification using Decision Trees

## Project Overview

This project uses Machine Learning to classify vehicles into four categories — Bus, Opel, Saab, and Van — based on their silhouette measurements.

The main objective was to understand and implement a Decision Tree classification workflow, evaluate model performance, and investigate how hyperparameter tuning affects generalization.

## Dataset

- **Dataset:** UCI Statlog Vehicle Silhouettes
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/149/statlog+vehicle+silhouettes)
- **Original downloaded data:** 846 rows
- **Cleaned data:** 845 rows
- **Input features:** 18 numerical features
- **Target classes:** Bus, Opel, Saab, Van

### Class Distribution After Cleaning

| Vehicle Class | Samples |
|---|---:|
| Bus | 217 |
| Opel | 212 |
| Saab | 217 |
| Van | 199 |

## Data Cleaning and Preparation

The dataset was checked for missing values and invalid target labels.

The following steps were performed:

- Identified an invalid target label (`204`).
- Removed the row containing the invalid target and missing feature value.
- Retained only the four expected vehicle classes.
- Checked the cleaned dataset before model training.
- Used an 80:20 train-test split with stratification to preserve class proportions.

## Exploratory Data Analysis

Exploratory Data Analysis was performed using feature histograms to understand the distributions of numerical measurements.

Some important features included:

- COMPACTNESS
- ELONGATEDNESS
- MAX.LENGTH ASPECT RATIO
- SCALED VARIANCE ALONG MINOR AXIS

## Machine Learning Workflow

### 1. Baseline Decision Tree

A Decision Tree Classifier was trained to establish baseline performance.

### 2. Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix
- Classification Report

### 3. Hyperparameter Tuning

GridSearchCV with 5-fold cross-validation was used to explore different Decision Tree configurations.

Macro F1 was selected as the scoring metric to give equal importance to all four vehicle classes.

### 4. Feature Importance

Feature importance was examined to understand which silhouette measurements contributed most to the tree's impurity reduction.

MAX.LENGTH ASPECT RATIO was among the most important features in the trained model.

### 5. Overfitting Analysis

Training and testing performance were compared to understand how well the model generalized to unseen samples.

## Model Results

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| Baseline Decision Tree | 68.64% | 68.78% |
| Tuned Decision Tree | 68.05% | 67.82% |

### Tuned Model: Training vs Testing

| Metric | Training | Testing |
|---|---:|---:|
| Accuracy | 78.25% | 68.05% |
| Macro F1 | 78.46% | 67.82% |

### Results Interpretation

Hyperparameter tuning reduced the difference between training and testing performance, indicating less overfitting compared with the earlier experiment.

However, the tuned model did not outperform the baseline on the test set.

This demonstrates that hyperparameter tuning does not guarantee better performance on unseen data. Model selection using cross-validation and final evaluation on a separate test set can produce different results.

## Key Learnings

Through this project, I learned:

- How Decision Trees make classification decisions using feature thresholds.
- Gini impurity, weighted Gini and impurity reduction.
- How to evaluate classification models using precision, recall, F1-score and confusion matrices.
- How GridSearchCV performs hyperparameter tuning using cross-validation.
- How to compare baseline and tuned models fairly.
- How to identify overfitting using training and testing metrics.
- Why a tuned model can perform worse than a baseline model on unseen data.

## Limitations

- The cleaned dataset contains 845 samples, which is relatively small.
- Some vehicle classes have overlapping silhouette characteristics.
- The Decision Tree model does not perfectly generalize to unseen samples.
- Hyperparameter tuning did not improve the final test score in this experiment.

## Conclusion

This project provided practical experience with the complete Decision Tree classification workflow, from data cleaning and exploratory analysis to model training, evaluation, and hyperparameter tuning.

Although the tuned model did not achieve higher test accuracy than the baseline, the experiment helped demonstrate the importance of generalization, fair model comparison, and honest evaluation.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
