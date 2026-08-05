import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Page configuration
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)


# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("Movies_dataset.csv")
    df.columns = df.columns.str.strip()
    df.fillna("", inplace=True)
    return df


df = load_data()


# Create content
df["Content"] = (
    df["Genre"].astype(str) + " " +
    df["Lead Star"].astype(str) + " " +
    df["Director"].astype(str) + " " +
    df["Music Director"].astype(str)
)


# TF-IDF
@st.cache_resource
def create_model(data):

    tfidf = TfidfVectorizer(stop_words="english")

    tfidf_matrix = tfidf.fit_transform(data["Content"])

    cosine_sim = cosine_similarity(tfidf_matrix)

    return cosine_sim


cosine_sim = create_model(df)


# Movie index
indices = pd.Series(
    df.index,
    index=df["Movie Name"]
).drop_duplicates()



# Recommendation function
def recommend(movie_name):

    movie_index = indices[movie_name]

    similarity_scores = list(
        enumerate(cosine_sim[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x:x[1],
        reverse=True
    )


    movie_indices = [
        i[0] for i in similarity_scores[1:6]
    ]


    return df.iloc[movie_indices][
        ["Movie Name","Genre","Director"]
    ]



# UI

st.title("🎬 Movie Recommendation System")

st.write(
    "Find movies similar to your favorite movie using "
    "TF-IDF and Cosine Similarity."
)


selected_movie = st.selectbox(
    "Choose a movie",
    sorted(df["Movie Name"].unique())
)


if st.button("Recommend Movies"):

    recommendations = recommend(selected_movie)

    st.subheader("Recommended Movies 🍿")

    for index,row in recommendations.iterrows():

        st.write("### 🎥", row["Movie Name"])
        st.write("Genre:", row["Genre"])
        st.write("Director:", row["Director"])
        st.divider()
