# Feature Scaling with Standardization (StandardScaler)

A hands-on Jupyter notebook that explains **why feature scaling matters** in machine learning and demonstrates **Standardization (Z-score scaling)** using scikit-learn on the Social Network Ads dataset.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

---

## Overview

Features in a dataset often live on very different scales. In this project, `Age` ranges roughly from 18 to 60, while `EstimatedSalary` runs into tens of thousands. Many ML algorithms are sensitive to this difference, so scaling the data is an essential preprocessing step.

This notebook walks through the full idea step by step: what standardization does, how it changes the data visually, how it affects different models, and how outliers influence it.

## What Is Standardization?

Standardization rescales each feature so that it has a **mean of 0** and a **standard deviation of 1**:

```
z = (x - mean) / std
```

Where `mean` and `std` are learned **only from the training set** to avoid data leakage.

## What the Notebook Covers

1. **Data loading and preparation:** loading `Social_Network_Ads.csv` and keeping the relevant columns (`Age`, `EstimatedSalary`, `Purchased`).
2. **Train/test split:** 70/30 split with `random_state=0`.
3. **Applying `StandardScaler`:** fit on the training set, transform both train and test sets.
4. **Verifying the result:** comparing `describe()` output before and after scaling.
5. **Visualizing the effect of scaling:**
   - Scatter plots (before vs. after)
   - KDE plots of both features together
   - Individual distribution comparisons for `Age` and `EstimatedSalary`
6. **Why scaling is important:** comparing model accuracy with and without scaling for:
   - Logistic Regression (scale-sensitive)
   - Decision Tree (scale-insensitive)
7. **Effect of outliers:** adding extreme data points and observing how standardization behaves when outliers are present.

## Key Takeaways

- Standardization changes the **scale** of the data, not the **shape** of its distribution.
- Distance-based and gradient-based models (Logistic Regression, KNN, SVM, neural networks, etc.) are sensitive to feature scale, so scaling usually helps them.
- Tree-based models (Decision Trees, Random Forests) split on thresholds and are generally **not affected** by scaling.
- Always **fit the scaler on the training data only**, then apply it to the test data.
- Standardization is influenced by outliers, since the mean and standard deviation are both affected by extreme values.

## Results

Fill this in with the numbers from your own run:

| Model               | Accuracy (Unscaled) | Accuracy (Scaled) |
| ------------------- | ------------------- | ----------------- |
| Logistic Regression | _your result_       | _your result_     |
| Decision Tree       | _your result_       | _your result_     |

## Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn

## Project Structure

```
.
├── FeatureScaling_Standardization_.ipynb   # Main notebook
├── Social_Network_Ads.csv                  # Dataset
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/RahulBhavsar7982/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install the dependencies**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

3. **Launch the notebook**
   ```bash
   jupyter notebook FeatureScaling_Standardization_.ipynb
   ```

> **Note:** The outlier section uses `df.append()`, which was removed in pandas 2.0. If you are on a recent pandas version, replace it with `pd.concat([df, new_rows], ignore_index=True)`.

## Dataset

The **Social Network Ads** dataset contains information about users of a social network and whether they purchased a product after seeing an advertisement.

| Column            | Description                            |
| ----------------- | -------------------------------------- |
| `Age`             | Age of the user                        |
| `EstimatedSalary` | Estimated salary of the user           |
| `Purchased`       | Target: 1 if purchased, otherwise 0    |

## Author

**Rahul Bhavsar**
B.Sc. Computer Science student | Aspiring Data Scientist
GitHub: [@RahulBhavsar7982](https://github.com/RahulBhavsar7982)

## Next Steps

- Compare with other techniques such as Min-Max Scaling, Robust Scaling, and Normalization
- Test the effect of scaling on more models (KNN, SVM)
- Build a `Pipeline` that combines scaling and modelling

---

If you found this useful, consider giving the repo a star.
