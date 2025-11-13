import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"C:\Users\sarthak\Desktop\AIML Task 1\Titanic-Dataset.csv")

print("✅ Dataset Loaded Successfully!\n")
print(df.info())

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

if 'Cabin' in df.columns:
    df.drop('Cabin', axis=1, inplace=True)

label_enc = LabelEncoder()

if 'Sex' in df.columns:
    df['Sex'] = label_enc.fit_transform(df['Sex'])

if 'Embarked' in df.columns:
    df['Embarked'] = label_enc.fit_transform(df['Embarked'])

for col in ['Name', 'Ticket']:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

scaler = StandardScaler()
num_cols = ['Age', 'Fare', 'SibSp', 'Parch']

num_cols = [col for col in num_cols if col in df.columns]
df[num_cols] = scaler.fit_transform(df[num_cols])

plt.figure(figsize=(10,6))
sns.boxplot(data=df[num_cols])
plt.title("Boxplots of Numerical Features (After Standardization)")
plt.show()

Q1 = df[num_cols].quantile(0.25)
Q3 = df[num_cols].quantile(0.75)
IQR = Q3 - Q1
df_clean = df[~((df[num_cols] < (Q1 - 1.5 * IQR)) | (df[num_cols] > (Q3 + 1.5 * IQR))).any(axis=1)]

print("\n✅ Cleaned Dataset Info:")
print(df_clean.info())
print("\n🧾 Sample Data:")
print(df_clean.head())

output_path = r"C:\Users\sarthak\Desktop\AIML Task 1\titanic_cleaned.csv"
df_clean.to_csv(output_path, index=False)
print(f"\n💾 Cleaned dataset saved as: {output_path}")
