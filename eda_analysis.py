import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Titanic dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Display first 5 rows
print(df.head())
# Basic Dataset Information

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())
# Graph 1: Survival Count

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x='Survived')

plt.title('Titanic Survival Count')
plt.xlabel('Survived (0 = No, 1 = Yes)')
plt.ylabel('Number of Passengers')

plt.savefig('visualizations/graph1_survival_count.png')
plt.show()
# Graph 2: Passenger Class Distribution

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x='Pclass')

plt.title('Passenger Class Distribution')
plt.xlabel('Passenger Class')
plt.ylabel('Number of Passengers')

plt.savefig('visualizations/graph2_passenger_class.png')
plt.show()
# Graph 3: Survival by Gender

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x='Sex', hue='Survived')

plt.title('Survival by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Passengers')

plt.legend(title='Survived', labels=['No', 'Yes'])

plt.savefig('visualizations/graph3_survival_by_gender.png')
plt.show()
# Graph 4: Age Distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x='Age', bins=20, kde=True)
plt.title('Age Distribution of Passengers')
plt.xlabel('Age')
plt.ylabel('Number of Passengers')
plt.savefig('visualizations/graph4_age_distribution.png')
plt.show()
# Graph 5: Fare Distribution
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x='Fare')
plt.title('Fare Distribution')
plt.xlabel('Fare')
plt.savefig('visualizations/graph5_fare_distribution.png')
plt.show()
# Graph 6: Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('visualizations/graph6_correlation_heatmap.png')
plt.show()