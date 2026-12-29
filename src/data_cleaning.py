
import pandas as pd
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "netflix_titles.csv"

df = pd.read_csv(file_path)

print("BEFORE DATA CLEANING")
print("-------------------------")
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Remove extra spaces from text columns
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# Fill missing values
columns_to_fill = [
    "director", "cast", "country",
    "rating", "duration", "date_added"
]

for column in columns_to_fill:
    df[column] = df[column].fillna("Unknown")

# Convert date column
df["date_added"] = pd.to_datetime(
    df["date_added"],
    errors="coerce"
)

# Save cleaned dataset
output_path = project_folder / "data" / "netflix_cleaned.csv"
df.to_csv(output_path, index=False)

print("\nAFTER DATA CLEANING")
print("-------------------------")
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

print("\nCleaned dataset saved successfully!")
print("File:", output_path)
