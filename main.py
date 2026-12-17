
import pickle
from difflib import get_close_matches
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load model
with open("movie_recommendation.pkl", "rb") as file:
    model = pickle.load(file)

df = model["movies"].reset_index(drop=True)
cosine_sim = model["cosine_sim"]

# Create FastAPI app
app = FastAPI(title="Movie Recommendation System")

# POST request model
class MovieRequest(BaseModel):
    movie_name: str
    n: int = 5

# Recommendation function
def get_recommendations(movie_name, n):

    if n < 1 or n > 20:
        raise HTTPException(status_code=400, detail="Enter n between 1 and 20")

    movie_list = df["Movie Name"].str.lower().tolist()
    movie_name = movie_name.strip().lower()

    if movie_name in movie_list:
        index = movie_list.index(movie_name)
    else:
        matches = get_close_matches(movie_name, movie_list, n=1, cutoff=0.6)

        if not matches:
            raise HTTPException(status_code=404, detail="Movie not found")

        index = movie_list.index(matches[0])

    scores = list(enumerate(cosine_sim[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [item for item in scores if item[0] != index]

    top_movies = scores[:n]

    result = df.iloc[[item[0] for item in top_movies]][
        ["Movie Name", "Genre", "Lead Star", "Director"]
    ].copy()

    result["Similarity Score"] = [
        round(item[1] * 100, 2) for item in top_movies
    ]

    return result.to_dict(orient="records")


@app.get("/")
def home():
    return {"message": "Movie Recommendation API is Running!"}


@app.get("/recommend/{movie_name}")
def recommend_get(movie_name: str, n: int = 5):
    return get_recommendations(movie_name, n)


@app.post("/recommend")
def recommend_post(request: MovieRequest):
    return get_recommendations(request.movie_name, request.n)
