import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("Movies_dataset.csv")
df.fillna("", inplace=True)

# Create content
df["Content"] = (
    df["Genre"] + " " +
    df["Lead Star"] + " " +
    df["Director"] + " " +
    df["Music Director"]
)

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["Content"])

# Cosine Similarity
cosine_sim = cosine_similarity(tfidf_matrix)

# Movie index
indices = pd.Series(df.index, index=df["Movie Name"]).drop_duplicates()

def recommend(movie_name):
    movie_index = indices[movie_name]

    similarity_scores = list(enumerate(cosine_sim[movie_index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    movie_indices = [i[0] for i in similarity_scores[1:6]]

    return df.iloc[movie_indices][["Movie Name","Genre","Director"]]

st.title("🎬 Movie Recommendation System")

selected_movie = st.selectbox(
    "Select Movie",
    sorted(df["Movie Name"].unique())
)

if st.button("Recommend"):
    result = recommend(selected_movie)
    st.success("Recommended Movies")
    st.dataframe(result)
