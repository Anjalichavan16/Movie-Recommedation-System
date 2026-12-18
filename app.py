
import streamlit as st
import pandas as pd
import requests
import pickle
import os
import re
import html
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from urllib.parse import quote

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CineMatch | Movie Intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

if not TMDB_API_KEY:
    try:
        TMDB_API_KEY = st.secrets["TMDB_API_KEY"]
    except (KeyError, FileNotFoundError):
        TMDB_API_KEY = None
# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_dataset():
    return pd.read_csv("Movies_dataset.csv")

df = load_dataset()

with open("movie_recommendation.pkl", "rb") as file:
    model = pickle.load(file)

movies = model["movies"].reset_index(drop=True)
cosine_sim = model["cosine_sim"]

df["Revenue(INR)"] = pd.to_numeric(
    df["Revenue(INR)"], errors="coerce"
)

df["Budget(INR)"] = pd.to_numeric(
    df["Budget(INR)"], errors="coerce"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080D1F, #11152F, #1B1740);
    color: white;
}

.block-container {
    padding-top: 0.8rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar Background */
[data-testid="stSidebar"] {
    background: #17132B !important;
    border-right: 2px solid #7C3AED;
}

/* Sidebar Text */
[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Sidebar Toggle Button */
[data-testid="stSidebarCollapsedControl"] button {
    background-color: #7C3AED !important;
    color: white !important;
    border-radius: 8px;
}

.hero {
    background: linear-gradient(120deg, #312E81, #6D28D9, #9333EA);
    padding: 27px 32px;
    border-radius: 20px;
    margin-bottom: 22px;
    box-shadow: 0 10px 35px rgba(109,40,217,0.25);
}

.hero h1 {
    color: white;
    font-size: 40px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #E9D5FF;
    font-size: 15px;
    margin: 5px 0;
}

.section-heading {
    color: #C4B5FD;
    font-size: 25px;
    font-weight: 750;
    margin: 15px 0 15px 0;
}

.metric-card {
    background: linear-gradient(145deg, #20234A, #29245A);
    border: 1px solid #49427F;
    padding: 20px;
    border-radius: 16px;
    min-height: 115px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.18);
}

.metric-label {
    color: #C4B5FD;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: white;
    font-size: 25px;
    font-weight: 800;
    margin-top: 10px;
}

.movie-card {
    background: linear-gradient(145deg, #1E1B4B, #312E81);
    border: 1px solid #51458F;
    border-radius: 16px;
    padding: 18px;
    min-height: 190px;
    margin-top: 10px;
    margin-bottom: 15px;
}

.movie-card h3 {
    color: white;
    font-size: 20px;
}

.movie-card p {
    color: #DDD6FE;
    font-size: 14px;
}

.poster-fallback {
    height: 310px;
    background: linear-gradient(145deg, #312E81, #6D28D9);
    border: 1px solid #7C3AED;
    border-radius: 14px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: white;
    text-align: center;
    padding: 15px;
}

.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #A855F7);
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    min-height: 43px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #9333EA, #C084FC);
    color: white;
    border: none;
}

[data-testid="stMetric"] {
    background: #20234A;
    border: 1px solid #49427F;
    padding: 15px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #C4B5FD;
}

[data-testid="stMetricValue"] {
    color: white;
}

.stTextInput input {
    border-radius: 10px;
}

.footer {
    text-align: center;
    color: #A5A3C7;
    padding: 20px;
    border-top: 1px solid #34345F;
    margin-top: 25px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def section_title(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def clean_title(title):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(title).lower()
    )


# ==========================================
# TMDB POSTER FUNCTION
# ==========================================

@st.cache_data(ttl=3600)
def get_movie_poster(movie_name):

    if not TMDB_API_KEY:
        return None

    url = "https://api.themoviedb.org/3/search/movie"

    params = {
        "api_key": TMDB_API_KEY,
        "query": movie_name
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        if response.status_code == 200:

            results = response.json().get("results", [])
            target = clean_title(movie_name)

            for item in results:

                title = clean_title(item.get("title", ""))
                original = clean_title(
                    item.get("original_title", "")
                )

                if target == title or target == original:

                    poster_path = item.get("poster_path")

                    if poster_path:
                        return (
                            "https://image.tmdb.org/t/p/w500"
                            + poster_path
                        )

    except requests.exceptions.RequestException:
        pass

    return None


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown(
    "<h1 style='color:#C4B5FD;'>🎬 CineMatch</h1>",
    unsafe_allow_html=True
)

st.sidebar.caption("MOVIE INTELLIGENCE PLATFORM")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Dataset",
        "Visualizations",
        "Prediction"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### About Project")
st.sidebar.caption(
    "AI-powered movie recommendation system "
    "using TF-IDF and Cosine Similarity."
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Built with Python | FastAPI | Streamlit"
)

# ==========================================
# COMMON HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🎬 CineMatch</h1>
    <p>Discover Movies. Explore Insights. Find Your Next Favourite.</p>
    <p>AI-Powered Movie Recommendation & Analytics Platform</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 1. DASHBOARD
# ==========================================

if page == "Dashboard":

    section_title("📊 Movie Intelligence Overview")

    total_movies = len(df)
    total_genres = df["Genre"].nunique()
    total_directors = df["Director"].nunique()
    total_actors = df["Lead Star"].nunique()

    avg_revenue = df["Revenue(INR)"].mean()
    total_revenue = df["Revenue(INR)"].sum()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("🎞️ TOTAL MOVIES", f"{total_movies:,}")

    with c2:
        metric_card("🎭 UNIQUE GENRES", f"{total_genres:,}")

    with c3:
        metric_card("🎬 DIRECTORS", f"{total_directors:,}")

    with c4:
        metric_card("⭐ LEAD ACTORS", f"{total_actors:,}")

    st.markdown("")

    c5, c6 = st.columns(2)

    with c5:
        metric_card(
            "💰 TOTAL REVENUE",
            f"₹{total_revenue:,.0f}"
        )

    with c6:
        metric_card(
            "📈 AVERAGE REVENUE",
            f"₹{avg_revenue:,.0f}"
        )

    section_title("📈 Key Movie Insights")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Top 5 Movie Genres**")

        genres = (
            df["Genre"].dropna()
            .astype(str)
            .str.split(",")
            .explode()
            .str.strip()
            .value_counts()
            .head(5)
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        genres.plot(
            kind="bar",
            ax=ax,
            color="#FF8C42",
            edgecolor="black"
        )

        ax.set_ylabel("Number of Movies")
        ax.set_xlabel("Genre")
        ax.tick_params(axis="x", rotation=30)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.markdown("**Top 5 Directors**")

        directors = df["Director"].value_counts().head(5)

        fig, ax = plt.subplots(figsize=(7, 4))

        directors.plot(
            kind="bar",
            ax=ax,
            color="#48CAE4",
            edgecolor="black"
        )

        ax.set_ylabel("Number of Movies")
        ax.set_xlabel("Director")
        ax.tick_params(axis="x", rotation=30)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    section_title("🏆 Top Movies by Revenue")

    top_revenue = df.nlargest(
        5, "Revenue(INR)"
    )[["Movie Name", "Revenue(INR)", "Budget(INR)"]]

    st.dataframe(
        top_revenue,
        use_container_width=True,
        hide_index=True
    )

    section_title("🎥 Movie Collection Preview")

    st.dataframe(
        df[["Movie Name", "Genre", "Lead Star", "Director"]].head(8),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 2. DATASET
# ==========================================

elif page == "Dataset":

    section_title("📂 Explore Movie Dataset")

    st.write(
        "Search, filter and explore the movie records "
        "used by the recommendation system."
    )

    search = st.text_input(
        "🔍 Search Movie Name",
        placeholder="Enter movie name..."
    )

    genre_options = sorted(
        df["Genre"].dropna().astype(str).unique().tolist()
    )

    selected_genre = st.selectbox(
        "Filter by Genre",
        ["All Genres"] + genre_options
    )

    filtered_df = df.copy()

    if search:
        filtered_df = filtered_df[
            filtered_df["Movie Name"]
            .astype(str)
            .str.contains(search, case=False, na=False)
        ]

    if selected_genre != "All Genres":
        filtered_df = filtered_df[
            filtered_df["Genre"]
            .astype(str)
            .str.contains(
                re.escape(selected_genre),
                case=False,
                na=False
            )
        ]

    st.metric("Matching Records", len(filtered_df))

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Filtered Dataset",
        data=filtered_df.to_csv(index=False),
        file_name="CineMatch_Dataset.csv",
        mime="text/csv"
    )


# ==========================================
# 3. VISUALIZATIONS
# ==========================================

elif page == "Visualizations":

    section_title("📊 Movie Data Visualizations")

    st.write(
        "Explore all eight visualizations created "
        "during the Machine Learning project."
    )

    # 1. Top 10 Genres

    st.subheader("1. Top 10 Movie Genres")

    genre_counts = (
        df["Genre"].dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    genre_counts.plot(
        kind="bar",
        ax=ax,
        color="#FF8C42",
        edgecolor="black"
    )

    ax.set_xlabel("Genre")
    ax.set_ylabel("Number of Movies")
    ax.set_title("Top 10 Movie Genres")
    ax.tick_params(axis="x", rotation=35)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # 2. Top 10 Directors

    st.subheader("2. Top 10 Directors")

    director_counts = df["Director"].value_counts().head(10)

    fig, ax = plt.subplots(figsize=(10, 5))

    director_counts.plot(
        kind="bar",
        ax=ax,
        color="#48CAE4",
        edgecolor="black"
    )

    ax.set_xlabel("Director")
    ax.set_ylabel("Number of Movies")
    ax.set_title("Top 10 Directors")
    ax.tick_params(axis="x", rotation=35)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # 3. Movies by Release Period

    st.subheader("3. Movies by Release Period")

    release_counts = df["Release Period"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.pie(
        release_counts.values,
        labels=release_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={
            "edgecolor": "black",
            "linewidth": 1
        }
    )

    ax.set_title("Movies by Release Period")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # 4. Revenue Distribution

    st.subheader("4. Movie Revenue Distribution")

    revenue = df["Revenue(INR)"].dropna()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        revenue,
        bins=20,
        color="#2A9D8F",
        edgecolor="black"
    )

    ax.set_xlabel("Revenue (INR)")
    ax.set_ylabel("Frequency")
    ax.set_title("Movie Revenue Distribution")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # 5. Budget vs Revenue

    st.subheader("5. Budget vs Revenue")

    budget_revenue = df[
        ["Budget(INR)", "Revenue(INR)"]
    ].dropna()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(
        budget_revenue["Budget(INR)"],
        budget_revenue["Revenue(INR)"],
        color="#E76F51",
        edgecolors="black",
        alpha=0.75
    )

    ax.set_xlabel("Budget (INR)")
    ax.set_ylabel("Revenue (INR)")
    ax.set_title("Budget vs Revenue")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # 6. Top 10 Lead Actors

    st.subheader("6. Top 10 Lead Actors")

    actor_counts = df["Lead Star"].value_counts().head(10)

    fig, ax = plt.subplots(figsize=(10, 5))

    actor_counts.sort_values().plot(
        kind="barh",
        ax=ax,
        color="#6A4C93",
        edgecolor="black"
    )

    ax.set_xlabel("Number of Movies")
    ax.set_ylabel("Lead Actor")
    ax.set_title("Top 10 Lead Actors")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # 7. Budget Distribution

    st.subheader("7. Movie Budget Distribution")

    budget = df["Budget(INR)"].dropna()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.boxplot(
        budget,
        patch_artist=True,
        boxprops=dict(facecolor="#F4A261"),
        medianprops=dict(color="black")
    )

    ax.set_ylabel("Budget (INR)")
    ax.set_title("Movie Budget Distribution")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # 8. Release Period Trend

    st.subheader("8. Movies by Release Period")

    release_trend = release_counts.sort_index()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        release_trend.index.astype(str),
        release_trend.values,
        marker="o",
        color="#E63946",
        linewidth=2
    )

    ax.set_xlabel("Release Period")
    ax.set_ylabel("Number of Movies")
    ax.set_title("Movies by Release Period")
    ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# 4. PREDICTION
# ==========================================

elif page == "Prediction":

    section_title("🤖 AI Movie Recommendation Engine")

    st.write(
        "Enter a movie title and discover similar movies "
        "using TF-IDF and Cosine Similarity."
    )

    col1, col2 = st.columns([3, 1])

    with col1:
        movie_name = st.text_input(
            "Movie Name",
            placeholder="Example: Chef, New York, Race 2"
        )

    with col2:
        n = st.selectbox(
            "Recommendations",
            [3, 5, 7, 10],
            index=1
        )

    if st.button(
        "✨ Discover Movies",
        use_container_width=True
    ):

        if movie_name.strip():

            with st.spinner("Finding your next favourite movies..."):

                try:

                    url = (
                            "https://cinematch-s7c2.onrender.com/recommend/"
                             + quote(movie_name.strip(), safe="")
                            )
                    response = requests.get(
                        url,
                        params={"n": n},
                        timeout=30
                    )

                    if response.status_code == 200:

                        recommendations = response.json()

                        st.success(
                            f"Found {len(recommendations)} recommendations!"
                        )

                        st.markdown("### 🌟 Recommended Movies")

                        for i in range(0, len(recommendations), 2):

                            cols = st.columns(2)

                            for j, col in enumerate(cols):

                                index = i + j

                                if index < len(recommendations):

                                    movie = recommendations[index]

                                    name = str(movie["Movie Name"])
                                    genre = str(movie["Genre"])
                                    actor = str(movie["Lead Star"])
                                    director = str(movie["Director"])

                                    score = float(
                                        movie["Similarity Score"]
                                    )

                                    with col:

                                        poster = get_movie_poster(name)

                                        if poster:
                                            st.image(
                                                poster,
                                                use_container_width=True
                                            )
                                        else:
                                            safe_name = html.escape(name)

                                            st.markdown(f"""
                                            <div class="poster-fallback">
                                                <h1>🎬</h1>
                                                <h3>{safe_name}</h3>
                                                <p>Poster currently unavailable</p>
                                            </div>
                                            """, unsafe_allow_html=True)

                                        safe_genre = html.escape(genre)
                                        safe_actor = html.escape(actor)
                                        safe_director = html.escape(director)

                                        st.markdown(f"""
                                        <div class="movie-card">
                                            <h3>{index + 1}. {html.escape(name)}</h3>
                                            <p>🎭 Genre: {safe_genre}</p>
                                            <p>⭐ Lead Star: {safe_actor}</p>
                                            <p>🎬 Director: {safe_director}</p>
                                            <p><b>Similarity Score: {score:.2f}%</b></p>
                                        </div>
                                        """, unsafe_allow_html=True)

                                        st.progress(
                                            min(max(score / 100, 0), 1)
                                        )

                    elif response.status_code == 404:

                        st.error(
                            "Movie not found. Please try another title."
                        )

                    else:

                        st.error(
                            f"API Error: {response.status_code}"
                        )

                except requests.exceptions.ConnectionError:

                    st.error(
                        "FastAPI is not running. Start the API server first."
                    )

                except requests.exceptions.RequestException as e:

                    st.error(f"Request failed: {e}")

        else:

            st.warning("Please enter a movie name.")


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <h3>🎬 CineMatch</h3>
    AI & Machine Learning Movie Recommendation Platform
    <br><br>
    Python • FastAPI • Streamlit • TF-IDF • Cosine Similarity
    <br><br>
    Movie data and images provided by TMDB.
    This product uses the TMDB API but is not endorsed or certified by TMDB.
</div>
""", unsafe_allow_html=True)
