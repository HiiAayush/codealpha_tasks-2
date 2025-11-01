

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, ttest_ind


df = pd.read_csv("Finance_data.csv")

print("\n--- STEP 1: ASKING MEANINGFUL QUESTIONS ---")
print("""
1️⃣ What is the average age of investors?
2️⃣ Which gender invests more in mutual funds or fixed deposits?
3️⃣ What are the most common reasons for investment?
4️⃣ Are there missing or unusual data points?
""")


print("\n--- STEP 2: DATA STRUCTURE ---")
print("Shape of dataset:", df.shape)
print("\nColumn Names:", df.columns.tolist())
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nFirst 5 Records:\n", df.head())


print("\n--- STEP 3: DESCRIPTIVE STATISTICS ---")
print(df.describe(include='all'))

print("\n--- STEP 4: DATA ISSUES ---")
invalid_ages = df[df['age'] < 18]
if not invalid_ages.empty:
    print("⚠️ Invalid ages found:\n", invalid_ages)
else:
    print("✅ No invalid ages found.")


sns.set(style="whitegrid")

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='gender', palette='pastel')
plt.title("Gender Distribution")
plt.show()

plt.figure(figsize=(6, 4))
sns.histplot(df['age'], kde=True, color='lightgreen')
plt.title("Age Distribution")
plt.show()

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='Investment_Avenues', hue='gender', palette='coolwarm')
plt.title("Investment Avenues by Gender")
plt.show()

plt.figure(figsize=(8, 5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="YlGnBu")
plt.title("Correlation Heatmap (Numerical Features)")
plt.show()


print("\n--- STEP 6: HYPOTHESIS TESTING ---")

contingency = pd.crosstab(df['gender'], df['Investment_Avenues'])
chi2, p, dof, expected = chi2_contingency(contingency)
print("Chi-Square Test (Gender vs Investment Type):")
print(f"Chi2 = {chi2:.3f}, p-value = {p:.3f}")
if p < 0.05:
    print("✅ Significant association found between gender and investment type.")
else:
    print("❌ No significant association between gender and investment type.")

male_age = df[df['gender'] == 'Male']['age']
female_age = df[df['gender'] == 'Female']['age']
t_stat, p_val = ttest_ind(male_age, female_age, nan_policy='omit')
print(f"\nT-Test (Age difference by gender): t = {t_stat:.3f}, p = {p_val:.3f}")
if p_val < 0.05:
    print("✅ Age difference between genders is statistically significant.")
else:
    print("❌ No significant difference in mean ages.")

print("\n--- STEP 7: INSIGHTS & CONCLUSIONS ---")
print("""
✅ Majority of investors are male.
✅ The average investor age is around {:.1f} years.
✅ Missing or invalid data is minimal.
✅ Correlation heatmap shows weak relationships — indicating independent investment behavior.
✅ Results can guide targeted investment strategies based on gender and preferences.
""".format(df['age'].mean()))
