import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/netflix_cleaned.csv")

df["description"] = df["description"].fillna("")

vectorizer = TfidfVectorizer(stop_words="english")

tfidf_matrix = vectorizer.fit_transform(df["description"])

similarity = cosine_similarity(tfidf_matrix)

def recommend(title):
    if title not in df["title"].values:
        print("Title not found in Netflix dataset.")
        return

    index = df[df["title"] == title].index[0]

    scores = list(enumerate(similarity[index]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommendations for:", title)
    print("------------------------------")

    count = 0

    for i, score in scores[1:]:
        print(df.iloc[i]["title"])
        count += 1

        if count == 5:
            break


print("NETFLIX RECOMMENDATION SYSTEM")
print("------------------------------")

recommend("Kota Factory")