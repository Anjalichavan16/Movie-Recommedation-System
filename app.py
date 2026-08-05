import streamlit as st
import pandas as pd
import pickle

movies = pd.read_csv("movies.csv")
similarity = pickle.load(open("similarity.pkl", "rb"))

st.title("🎬 Movie Recommendation System")

movie = st.selectbox("Select a Movie", movies['title'].values)

if st.button("Recommend"):
    st.write("Recommended movies will appear here")
