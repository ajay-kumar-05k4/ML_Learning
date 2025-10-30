import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from scipy import stats

# Load diabetes dataset
diabetes = load_diabetes()
data = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
data['Target'] = diabetes.target

# 1. Mean, Median, Mode for numerical columns (BMI, BP)
mean_values = data[['bmi', 'bp']].mean()
median_values = data[['bmi', 'bp']].median()
mode_values = data[['bmi', 'bp']].mode().iloc[0]

print("\nMean values:\n", mean_values)
print("\nMedian values:\n", median_values)
print("\nMode values:\n", mode_values)

# 2. ANOVA - Test if Target differs by BMI quartiles
data['BMI Category'] = pd.qcut(data['bmi'], 3, labels=['Low', 'Medium', 'High'])
groups =[data[data['BMI Category'] == cat]['Target'] for cat in data['BMI Category'].unique()]

# Perform ANOVA
f_statistic, p_value = stats.f_oneway(*groups)
print("\nANOVA result: F-statistic = {:.3f}, P-value = {:.3f}".format(f_statistic, p_value))

# 3. Chi-square Test for independence between Sex and Target Category
data['Target Category'] = pd.qcut(data['Target'], 3, labels=['Low', 'Medium', 'High'])

# Create contingency table for Sex vs Target Category
contingency_table = pd.crosstab(data['sex'], data['Target Category'])

# Perform Chi-square test
chi2_stat, p_val, dof, expected = stats.chi2_contingency(contingency_table)

print("\nChi-square Test: Chi2-statistic = {:.3f}, P-value = {:.3f}".format(chi2_stat, p_val))
print("Degrees of Freedom: ", dof)
print("Expected Frequencies:\n", expected)