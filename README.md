# 🎬 CineMatch – AI-Powered Movie Recommendation System

CineMatch is an AI-powered Movie Recommendation System that helps users discover similar movies based on their interests.

The system uses **TF-IDF Vectorization** and **Cosine Similarity** to recommend movies based on genre, actors, directors, music directors, and other movie attributes.

## 🚀 Live Demo

**Explore CineMatch:**  
[Click Here to Open Live Application](https://cinematch-anjali-nz7faru2spcnpiznpyzh4b.streamlit.app/)

**API Documentation:**  
[FastAPI Swagger Documentation](https://cinematch-s7c2.onrender.com/docs)

## ✨ Features

- AI-based movie recommendations
- Content-based filtering
- TF-IDF Vectorization
- Cosine Similarity
- FastAPI backend
- Interactive Streamlit dashboard
- Movie dataset exploration
- 8 Data Visualizations
- Movie posters using TMDB API
- Similarity score for recommendations
- Searchable and downloadable dataset

  ## 📸 Project Screenshots

### Dashboard
![Dashboard](Dashboard.jpg)

### Dataset
![Dataset](Dataset.jpg)

### Visualizations
![Visualizations](Visualisation.jpg)

### Prediction
![Prediction](Prediction.jpg)

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- FastAPI
- Streamlit
- TMDB API
- TF-IDF
- Cosine Similarity

## 📂 Project Structure

```text
Movie-Recommedation-System/
│
├── Movie__Recommendation_System.ipynb
├── Movies_dataset.csv
├── main.py
├── app.py
├── movie_recommendation.pkl
├── requirements.txt
├── .gitignore
├── README.md
└── screenshots/
```

## ⚙️ Installation & Setup

### 1. Clone Repository

```bash
git clone https://github.com/Anjalichavan16/Movie-Recommedation-System.git
```

### 2. Navigate to Project Folder

```bash
cd Movie-Recommedation-System
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure TMDB API Key

Create a `.env` file in the project folder:

```text
TMDB_API_KEY=your_api_key_here
```

Replace `your_api_key_here` with your own TMDB API key.

### 7. Run FastAPI Backend

```bash
uvicorn main:app --reload
```

API Documentation:

```text
http://127.0.0.1:8000/docs
```

### 8. Run Streamlit Application

Open another terminal:

```bash
streamlit run app.py
```

Application URL:

```text
http://localhost:8501
```

## 🧠 Machine Learning Approach

**1. Data Preprocessing**
- Removed duplicate records.
- Handled missing values.
- Prepared movie-related text features.

**2. Feature Engineering**
- Combined Genre, Lead Star, Director, Music Director, Release Period, and other attributes.

**3. TF-IDF Vectorization**
- Converted textual movie information into numerical vectors.

**4. Cosine Similarity**
- Calculated similarity between movies.
- Retrieved the most similar movies.

## 📊 Data Visualizations

The project includes:

1. Top 10 Movie Genres
2. Top 10 Directors
3. Movies by Release Period
4. Movie Revenue Distribution
5. Budget vs Revenue
6. Top 10 Lead Actors
7. Movie Budget Distribution
8. Movies by Release Period Trend

## 🎯 Project Objective

To build an interactive and intelligent movie recommendation platform that combines Machine Learning, Data Analytics, and API development to improve movie discovery.

## 👩‍💻 Developed By

**Anjali Chavan**  
AI & Machine Learning Developer

[LinkedIn](https://www.linkedin.com/in/anjali-r-chavan/)  
[GitHub](https://github.com/Anjalichavan16)

---

*Movie data and images provided by TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.*
