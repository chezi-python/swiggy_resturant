import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Swiggy Restaurant Finder",
    page_icon="🍽️",
    layout="wide"
)

# =====================================================
# LOAD DATA
# =====================================================
@st.cache_data
def load_data():
    cleaned_df = pd.read_csv("cleaned_data.csv")
    encoded_df = pd.read_csv("encoded_data.csv")
    return cleaned_df, encoded_df


# =====================================================
# HELPER: FIND NEAREST AVAILABLE CITY (DATA-DRIVEN)
# =====================================================
def find_nearest_city(cleaned_df, selected_city):
    """
    Nearest city based on highest restaurant availability
    excluding the selected city.
    """
    city_counts = (
        cleaned_df["city"]
        .value_counts()
        .reset_index()
    )
    city_counts.columns = ["city", "count"]

    city_counts = city_counts[city_counts["city"] != selected_city]

    return city_counts.iloc[0]["city"]


# =====================================================
# RECOMMENDER CLASS
# =====================================================
class RestaurantRecommender:
    def __init__(self):
        self.cleaned_df = None
        self.encoded_df = None
        self.feature_names = None

    def set_data(self, cleaned_df, encoded_df):
        self.cleaned_df = cleaned_df.reset_index(drop=True)
        self.encoded_df = encoded_df.reset_index(drop=True)
        self.feature_names = encoded_df.columns.tolist()

    def build_user_vector(self, cuisine, min_rating, max_cost):
        user_vector = np.zeros(len(self.feature_names))

        if cuisine != "All":
            col = f"cuisine_{cuisine}"
            if col in self.feature_names:
                user_vector[self.feature_names.index(col)] = 1

        if "rating" in self.feature_names:
            user_vector[self.feature_names.index("rating")] = min_rating

        if "cost" in self.feature_names:
            user_vector[self.feature_names.index("cost")] = max_cost

        return user_vector

    def recommend(self, user_vector, top_n):
        weights = np.ones(len(self.feature_names))
        for i, col in enumerate(self.feature_names):
            if col.startswith("cuisine_"):
                weights[i] = 3.0
            elif col == "rating":
                weights[i] = 4.0
            elif col == "cost":
                weights[i] = 2.0

        weighted_data = self.encoded_df.values * weights
        weighted_user = user_vector * weights

        similarity = cosine_similarity(
            [weighted_user], weighted_data
        )[0]

        top_idx = np.argsort(similarity)[::-1][:top_n]

        scores = similarity[top_idx]
        norm_scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

        results = self.cleaned_df.iloc[top_idx].copy()
        results["progress_score"] = norm_scores

        return results


# =====================================================
# STREAMLIT UI
# =====================================================
def main():
    st.title("🍕 Swiggy Restaurant Finder")
    st.markdown("City-based restaurant recommendation with smart fallback")

    cleaned_df, encoded_df = load_data()
    recommender = RestaurantRecommender()

    # ---------------- Sidebar ----------------
    st.sidebar.header("🔍 Filters")

    selected_city = st.sidebar.selectbox(
        "Select City",
        sorted(cleaned_df["city"].unique())
    )

    cuisine_list = (
        cleaned_df["cuisine"]
        .str.split(",")
        .explode()
        .dropna()
        .unique()
    )

    cuisine = st.sidebar.selectbox(
        "Cuisine",
        ["All"] + sorted(cuisine_list)
    )

    min_rating = st.sidebar.slider("Minimum Rating", 0.0, 5.0, 3.5, 0.1)
    max_cost = st.sidebar.slider("Maximum Cost (₹)", 50, 5000, 1000, 50)
    top_n = st.sidebar.slider("Number of Restaurants", 1, 20, 5)

    # ---------------- Recommendation ----------------
    if st.sidebar.button("Find Restaurants 🚀"):
        with st.spinner("Searching restaurants..."):

            # -------- Try selected city --------
            city_df = cleaned_df[cleaned_df["city"] == selected_city]

            if cuisine != "All":
                city_df = city_df[
                    city_df["cuisine"].str.contains(cuisine, case=False)
                ]

            city_df = city_df[
                (city_df["rating"] >= min_rating) &
                (city_df["cost"] <= max_cost)
            ]

            used_city = selected_city

            # -------- FALLBACK TO NEAREST CITY --------
            if city_df.empty:
                fallback_city = find_nearest_city(cleaned_df, selected_city)
                st.warning(
                    f"No restaurants found in **{selected_city}**. "
                    f"Showing results from **nearest available city: {fallback_city}**"
                )

                city_df = cleaned_df[cleaned_df["city"] == fallback_city]

                if cuisine != "All":
                    city_df = city_df[
                        city_df["cuisine"].str.contains(cuisine, case=False)
                    ]

                city_df = city_df[
                    (city_df["rating"] >= min_rating) &
                    (city_df["cost"] <= max_cost)
                ]

                used_city = fallback_city

            if city_df.empty:
                st.error("No restaurants available even in fallback cities.")
                return

            city_encoded = encoded_df.loc[city_df.index]

            recommender.set_data(city_df, city_encoded)

            user_vector = recommender.build_user_vector(
                cuisine, min_rating, max_cost
            )

            results = recommender.recommend(user_vector, top_n)

            # ---------------- DISPLAY ----------------
            st.subheader(f"🍽️ Restaurants in {used_city}")

            for _, row in results.iterrows():
                with st.container():
                    col1, col2, col3 = st.columns([4, 1, 1])

                    with col1:
                        st.markdown(f"### {row['name']}")
                        st.write(f"🍽️ {row['cuisine']}")
                        st.write(f"🏠 {row['address']}")

                    with col2:
                        st.metric("Rating ⭐", row["rating"])

                    with col3:
                        st.metric("Cost ₹", int(row["cost"]))

                    st.progress(float(row["progress_score"]))
                    st.divider()


# =====================================================
# RUN
# =====================================================
if __name__ == "__main__":
    main()
