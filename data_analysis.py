
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(BASE_DIR / "titanic.csv")

print("=" * 50)
print("REAL-WORLD DATASET ANALYSIS")
print("=" * 50)

# 1. Explore dataset
print("\n1. DATASET OVERVIEW")
print("Shape:", df.shape)
print("\nFirst five records:")
print(df.head())
print("\nDataset information:")
df.info()

# 2. Check missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum())

# 3. Check and remove duplicates
print("\n3. DUPLICATE RECORDS")
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()

# 4. Handle missing values
for column in df.select_dtypes(include=np.number).columns:
    df[column] = df[column].fillna(df[column].median())

for column in df.select_dtypes(include="object").columns:
    mode_values = df[column].mode()
    if not mode_values.empty:
        df[column] = df[column].fillna(mode_values[0])

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# 5. Statistical analysis
print("\n4. STATISTICAL SUMMARY")
print(df.describe())

# 6. Filtering and sorting
print("\n5. FILTERING AND SORTING")
if "Age" in df.columns:
    adults = df[df["Age"] >= 18]
    print("Adult passengers:", len(adults))

if "Fare" in df.columns:
    print("\nTop 5 highest fares:")
    print(df.sort_values("Fare", ascending=False).head())

# 7. Grouping and aggregation
print("\n6. GROUP ANALYSIS")
if "Pclass" in df.columns and "Survived" in df.columns:
    print(df.groupby("Pclass")["Survived"].agg(["mean", "count"]))

# 8. Relationship analysis
print("\n7. CORRELATION ANALYSIS")
numeric_df = df.select_dtypes(include=np.number)
print(numeric_df.corr())

# 9. Visualizations
if "Pclass" in df.columns and "Survived" in df.columns:
    df.groupby("Pclass")["Survived"].mean().plot(kind="bar")
    plt.title("Survival Rate by Passenger Class")
    plt.xlabel("Passenger Class")
    plt.ylabel("Survival Rate")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "survival_by_class.png")
    plt.show()

if "Age" in df.columns:
    plt.figure(figsize=(8, 5))
    df["Age"].hist(bins=20)
    plt.title("Passenger Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Number of Passengers")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "age_distribution.png")
    plt.show()

if "Fare" in df.columns:
    plt.figure(figsize=(8, 5))
    df["Fare"].hist(bins=20)
    plt.title("Passenger Fare Distribution")
    plt.xlabel("Fare")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fare_distribution.png")
    plt.show()

# 10. Save cleaned dataset
df.to_csv(OUTPUT_DIR / "cleaned_titanic.csv", index=False)

# 11. Generate summary report
with open(OUTPUT_DIR / "analysis_summary.txt", "w") as file:
    file.write("REAL-WORLD DATASET ANALYSIS REPORT\n")
    file.write("=" * 40 + "\n")
    file.write(f"Total Records: {len(df)}\n")
    file.write(f"Total Columns: {len(df.columns)}\n")
    file.write(f"Duplicate Records Remaining: {df.duplicated().sum()}\n")
    if "Survived" in df.columns:
        file.write(f"Overall Survival Rate: {df['Survived'].mean():.2%}\n")
    file.write("\nDataset Analysis Completed Successfully.\n")

print("\nALL ANALYSIS COMPLETED!")
print("Check the outputs folder.")
