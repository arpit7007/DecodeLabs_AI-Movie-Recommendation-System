import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Load Dataset
# ----------------------------

movies = pd.read_csv("movies.csv")

# ----------------------------
# TF-IDF Vectorization
# ----------------------------

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(movies["description"])

# ----------------------------
# Cosine Similarity Matrix
# ----------------------------

similarity = cosine_similarity(tfidf_matrix)

# ----------------------------
# Recommendation Function
# ----------------------------

def recommend(movie_name):

    if movie_name not in movies["title"].values:
        return None

    index = movies[movies["title"] == movie_name].index[0]

    scores = list(enumerate(similarity[index]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    scores = scores[1:6]

    recommendations = []

    for i, score in scores:
        recommendations.append(
            (
                movies.iloc[i]["title"],
                round(score * 100, 2)
            )
        )

    return recommendations

# ----------------------------
# Streamlit UI
# ----------------------------

st.title("Movie Recommendation System")

st.write("Content-Based Recommendation using TF-IDF + Cosine Similarity")

movie = st.selectbox(
    "Select a Movie",
    movies["title"]
)

if st.button("Recommend"):

    result = recommend(movie)

    st.subheader("Recommended Movies")

    for name, score in result:

        st.write(f"{name}  ({score}% Match)")