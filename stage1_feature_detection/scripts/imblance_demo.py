import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from collections import Counter
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN
from sklearn.model_selection import train_test_split

# 创建一个不平衡的数据集
X, y = make_classification(n_samples=1000, n_features=20, n_informative=2,
                          n_redundant=10, n_classes=2, weights=[0.9, 0.1],
                          random_state=42)

# 查看原始数据分布
print("原始数据分布:", Counter(y))

# 分割数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1. 随机过采样 (Random Oversampling)
ros = RandomOverSampler(random_state=42)
X_ros, y_ros = ros.fit_resample(X_train, y_train)
print("\n随机过采样后分布:", Counter(y_ros))

# 2. SMOTE (Synthetic Minority Over-sampling Technique)
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_train, y_train)
print("\nSMOTE过采样后分布:", Counter(y_smote))

# 3. 随机欠采样 (Random Undersampling)
rus = RandomUnderSampler(random_state=42)
X_rus, y_rus = rus.fit_resample(X_train, y_train)
print("\n随机欠采样后分布:", Counter(y_rus))

# 4. 组合方法: SMOTE + ENN (Edited Nearest Neighbors)
smote_enn = SMOTEENN(random_state=42)
X_smote_enn, y_smote_enn = smote_enn.fit_resample(X_train, y_train)
print("\nSMOTE+ENN后分布:", Counter(y_smote_enn))