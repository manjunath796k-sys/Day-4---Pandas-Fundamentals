# --------------------------------
# DAY 4 - PANDAS FUNDAMENTALS
# Dataset: Titanic-Dataset.csv
# --------------------------------

import pandas as pd
import os


# 1. LOAD DATASET

print("\n========== LOAD DATASET ==========")

df = pd.read_csv("Titanic-Dataset.csv")

print("Dataset Loaded Successfully")
print(df.head())


# 2. FIRST 5 AND LAST 5 RECORDS

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== LAST 5 RECORDS ==========")
print(df.tail())


# 3. DATASET STRUCTURE

print("\n========== DATASET INFO ==========")
df.info()

print("\n========== DESCRIBE ==========")
print(df.describe())


# 4. TOTAL ROWS AND COLUMNS

print("\n========== SHAPE ==========")

rows, cols = df.shape

print("Total Rows:", rows)
print("Total Columns:", cols)


# 5. SELECTED COLUMNS

print("\n========== SELECTED COLUMNS ==========")

print(df[["PassengerId", "Name", "Age", "Fare"]].head())


# 6. LOC[] EXAMPLE

print("\n========== LOC EXAMPLE ==========")

print(df.loc[0:5, ["Name", "Age", "Sex"]])


# 7. ILOC[] EXAMPLE

print("\n========== ILOC EXAMPLE ==========")

print(df.iloc[0:5, 0:4])


# 8. MISSING VALUES

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())


# 9. FILTERING (3 CONDITIONS)

print("\n========== AGE > 30 ==========")

print(df[df["Age"] > 30])

print("\n========== FEMALE PASSENGERS ==========")

print(df[df["Sex"] == "female"])

print("\n========== FARE > 100 ==========")

print(df[df["Fare"] > 100])


# 10. SORTING

print("\n========== AGE ASCENDING ==========")

print(df.sort_values(by="Age").head())

print("\n========== AGE DESCENDING ==========")

print(df.sort_values(by="Age", ascending=False).head())


# 11. SUMMARY STATISTICS

print("\n========== SUMMARY STATISTICS ==========")

print("Mean Age :", df["Age"].mean())
print("Median Age :", df["Age"].median())
print("Minimum Age :", df["Age"].min())
print("Maximum Age :", df["Age"].max())


# 12. DUPLICATE RECORDS

print("\n========== DUPLICATES ==========")

duplicates = df.duplicated().sum()

print("Duplicate Records:", duplicates)

df = df.drop_duplicates()


# 13. NUMERIC THRESHOLD

print("\n========== FARE > 200 ==========")

print(df[df["Fare"] > 200])


# 14. TOP 10 HIGHEST FARES

print("\n========== TOP 10 FARES ==========")

top10 = df.nlargest(10, "Fare")

print(top10[["Name", "Fare"]])


# 15. VALUE COUNTS

print("\n========== GENDER COUNT ==========")

print(df["Sex"].value_counts())


# 16. NEW CALCULATED COLUMN

print("\n========== NEW COLUMN ==========")

df["Fare_With_Tax"] = df["Fare"] * 1.18

print(df[["Fare", "Fare_With_Tax"]].head())


# 17. GROUP BY CATEGORY

print("\n========== GROUP BY PCLASS ==========")

group_result = df.groupby("Pclass").agg({
    "Age": "mean",
    "Fare": ["mean", "max", "min"]
})

print(group_result)


# 18. HANDLE MISSING VALUES

print("\n========== FILL MISSING AGE ==========")

df["Age"] = df["Age"].fillna(df["Age"].mean())

print(df["Age"].isnull().sum())

# 19. EXPORT CLEAN DATASET

os.makedirs("output", exist_ok=True)

df.to_csv(
    "output/cleaned_titanic.csv",
    index=False
)

print("\nCleaned dataset exported successfully!")

# 20. INSIGHTS

print("\n========== INSIGHTS ==========")

print("Average Age:", round(df["Age"].mean(), 2))
print("Highest Fare:", df["Fare"].max())
print("Most Common Gender:")
print(df["Sex"].value_counts().idxmax())