# Banknote Authentication – Project 05

**Author:** Reginald D. Anderson II  
**Course:** CAP 4620 – Artificial Intelligence

## Project overview

The goal of this project is to use a decision tree to tell the difference between genuine and forged banknotes. I used the UCI Banknote Authentication dataset, which contains 1,372 samples and four features: variance, skewness, curtosis (kurtosis), and entropy. My main metric was accuracy, and the hyperparameter I tested was `max_depth`.

## Method

I ran the notebook on NRP JupyterHub using Python and scikit-learn. I split the dataset into 1,029 training samples and 343 testing samples. I explored PCA, standardization, and missing-value imputation, then used stratified 5-fold cross-validation to compare models and tune the decision tree. I used a random seed of 42.

## Results

| Model | Mean CV accuracy | Standard deviation |
|---|---:|---:|
| Majority class (dummy) | 55.5% | 0.2 percentage points |
| Gaussian naive Bayes | 83.5% | 2.9 percentage points |
| Logistic regression | 98.4% | 0.7 percentage points |
| Decision tree | 98.5% | 0.3 percentage points |

| Final model metric | Result |
|---|---:|
| Best max_depth | 6 |
| Test accuracy | 98.5% |
| Balanced accuracy | 98.6% |
| Macro F1 | 0.985 |
| ROC AUC | 0.986 |

## Figures

### Figure 1: Class Balance

![Class Balance](figures/fig01_class_balance.png)

### Figure 2: Pca Scree

![Pca Scree](figures/fig02_pca_scree.png)

### Figure 3: Imputation

![Imputation](figures/fig03_imputation.png)

### Figure 4: Cv Folds

![Cv Folds](figures/fig04_cv_folds.png)

### Figure 5: Model Comparison

![Model Comparison](figures/fig05_model_comparison.png)

### Figure 6: Learning Curve

![Learning Curve](figures/fig06_learning_curve.png)

### Figure 7: Validation Curve

![Validation Curve](figures/fig07_validation_curve.png)

### Figure 8: Confusion Matrix

![Confusion Matrix](figures/fig08_confusion_matrix.png)

### Figure 9: Per Class Metrics

![Per Class Metrics](figures/fig09_per_class_metrics.png)

### Figure 10: Roc Curve

![Roc Curve](figures/fig10_roc_curve.png)

### Figure 11: Tree Depth3

![Tree Depth3](figures/fig11_tree_depth3.png)

## Three technical insights

1. **Figure 4 – Cross-validation:** The decision tree averaged 98.5% accuracy with a standard deviation of 0.3 percentage points. The scores were close across all five folds, which shows that the model was pretty consistent across different splits of the training data.
2. **Figure 7 – Validation curve:** At depth 1, the CV accuracy was only 83.8%, which shows that the tree was too simple. At depth 6, the CV accuracy reached 98.5%, and increasing the depth after that did not improve the score. That is why I chose depth 6.
3. **Figure 8 – Confusion matrix:** The model correctly classified 187 genuine and 151 forged banknotes. It incorrectly flagged four genuine notes and missed one forged note. Missing a forged note matters because it could cause a bank to lose money.

## Project challenge

The smaller tree with a depth of 3 had a CV accuracy of 94.07%, while the best tree had a CV accuracy of 98.54%. We lost about 4.47 percentage points in accuracy, but the smaller tree is easier to understand and follow (Figure 11). I would still choose the best tree because when dealing with money, it is important to make as few mistakes as possible.

## Limitations

The dataset only has 1,372 samples and four features. The high accuracy does not guarantee that the model will work just as well on new types of counterfeit banknotes. The original dataset also had no missing values, so the missing-data experiment was simulated. I would test the model on more recent and diverse banknotes before using it in an actual bank.

## Reproducing the project

Open `Project_05_banknote_authentication.ipynb` in NRP JupyterHub from the repository root. Make sure the `data/` and `figures/` folders exist before running the notebook. Run all cells from top to bottom to reproduce the results and figures. The notebook uses a fixed random seed of 42.
