
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent

df = pd.read_csv(project_folder / "data" / "netflix_cleaned.csv")

charts_folder = project_folder / "outputs" / "charts"
charts_folder.mkdir(parents=True, exist_ok=True)

plt.style.use("dark_background")

# 1. Movies vs TV Shows
type_counts = df["type"].value_counts()

plt.figure(figsize=(8, 5))
type_counts.plot(kind="bar", color=["#E50914", "#B20710"])
plt.title("Movies vs TV Shows")
plt.xlabel("Content Type")
plt.ylabel("Number of Titles")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(charts_folder / "movies_vs_tvshows.png")
plt.close()

# 2. Top 10 Countries
countries = df["country"].dropna().str.split(", ").explode()
countries = countries[countries != "Unknown"]
country_counts = countries.value_counts().head(10)

plt.figure(figsize=(10, 6))
country_counts.sort_values().plot(kind="barh", color="#E50914")
plt.title("Top 10 Countries on Netflix")
plt.xlabel("Number of Titles")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig(charts_folder / "top_countries.png")
plt.close()

# 3. Top 10 Genres
genres = df["listed_in"].str.split(", ").explode()
genre_counts = genres.value_counts().head(10)

plt.figure(figsize=(10, 6))
genre_counts.sort_values().plot(kind="barh", color="#E50914")
plt.title("Top 10 Netflix Genres")
plt.xlabel("Number of Titles")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig(charts_folder / "top_genres.png")
plt.close()

# 4. Content Added by Year
df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
year_counts = df["date_added"].dt.year.value_counts().sort_index()

plt.figure(figsize=(10, 5))
year_counts.plot(kind="line", marker="o", color="#E50914")
plt.title("Netflix Content Added by Year")
plt.xlabel("Year")
plt.ylabel("Number of Titles")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(charts_folder / "content_by_year.png")
plt.close()

print("All charts created successfully!")
print("Charts saved in:", charts_folder)
