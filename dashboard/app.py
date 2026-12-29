
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PAGE SETTINGS
st.set_page_config(
    page_title="Netflix Content Analytics",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# LOAD DATA
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "netflix_cleaned.csv"

df = pd.read_csv(DATA_PATH)

# PREPARE DATA
df["description"] = df["description"].fillna("")
df["listed_in"] = df["listed_in"].fillna("")
df["title"] = df["title"].fillna("Unknown")

df["date_added"] = pd.to_datetime(
    df["date_added"], errors="coerce"
)

# CUSTOM CSS
st.markdown("""
<style>

.stApp {
    background: #080808;
    color: white;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 0.5rem;
    max-width: 1600px;
}

header {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

.main-title {
    color: #E50914;
    font-size: 43px;
    font-weight: 900;
    letter-spacing: 3px;
    line-height: 1.1;
}

.main-subtitle {
    color: #eeeeee;
    font-size: 17px;
    font-weight: bold;
    letter-spacing: 2px;
}

.tagline {
    color: #999999;
    font-size: 12px;
}

.metric-card {
    background: linear-gradient(120deg, #242424, #111111);
    border: 1px solid #444444;
    border-left: 6px solid #E50914;
    border-radius: 12px;
    padding: 15px 8px;
    text-align: center;
    min-height: 105px;
}

.metric-label {
    color: #bbbbbb;
    font-size: 14px;
    font-weight: bold;
}

.metric-number {
    color: white;
    font-size: 30px;
    font-weight: 900;
    margin-top: 5px;
}

.panel {
    background: #151515;
    border: 1px solid #5b2424;
    border-radius: 10px;
    padding: 10px;
}

.section-heading {
    color: white;
    font-size: 18px;
    font-weight: bold;
    margin-bottom: 4px;
}

.stTextInput input {
    background: #171717;
    color: white;
    border: 1px solid #777777;
    border-radius: 8px;
}

.stButton button {
    background: #E50914;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: bold;
    min-height: 42px;
}

.stButton button:hover {
    background: #b20710;
    color: white;
    border: 1px solid #ff3333;
}

div[data-testid="stDataFrame"] {
    background: #151515;
}

div[data-testid="stAlert"] {
    background: #242424;
}

</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown("""
<div style="
background:linear-gradient(100deg,#190000,#080808 65%);
padding:18px;
border-bottom:2px solid #E50914;
border-radius:10px;
">
<div class="main-title">N | NETFLIX</div>
<div class="main-subtitle">CONTENT ANALYTICS & INSIGHTS</div>
<div class="tagline">Explore. Analyze. Discover.</div>
</div>
""", unsafe_allow_html=True)

st.write("")

# METRICS
total_titles = len(df)
total_movies = (df["type"] == "Movie").sum()
total_shows = (df["type"] == "TV Show").sum()

country_list = (
    df["country"]
    .dropna()
    .astype(str)
    .str.split(", ")
    .explode()
)

country_list = country_list[
    (country_list != "Unknown") & (country_list != "")
]

total_countries = country_list.nunique()

col1, col2, col3, col4 = st.columns(4)

metric_data = [
    (col1, "TOTAL TITLES", total_titles),
    (col2, "MOVIES", total_movies),
    (col3, "TV SHOWS", total_shows),
    (col4, "COUNTRIES", total_countries)
]

for col, label, number in metric_data:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-number">{number:,}</div>
        </div>
        """, unsafe_allow_html=True)

st.write("")

# CHART DATA
type_data = df["type"].value_counts().reset_index()
type_data.columns = ["Type", "Count"]

country_data = (
    country_list.value_counts()
    .head(10)
    .sort_values()
    .reset_index()
)
country_data.columns = ["Country", "Count"]

genre_list = (
    df["listed_in"]
    .str.split(", ")
    .explode()
)

genre_data = (
    genre_list.value_counts()
    .head(10)
    .sort_values()
    .reset_index()
)
genre_data.columns = ["Genre", "Count"]

year_data = (
    df.dropna(subset=["date_added"])
    .assign(Year=lambda x: x["date_added"].dt.year)
    .groupby("Year")
    .size()
    .reset_index(name="Count")
)

# COMMON CHART SETTINGS
common_layout = dict(
    template="plotly_dark",
    paper_bgcolor="#151515",
    plot_bgcolor="#151515",
    font=dict(color="white", size=11),
    margin=dict(l=10, r=15, t=15, b=25),
    height=265
)

# FIRST CHART ROW
left, right = st.columns(2, gap="medium")

with left:
    st.markdown(
        '<div class="section-heading">● Movies vs TV Shows</div>',
        unsafe_allow_html=True
    )

    fig1 = px.pie(
        type_data,
        names="Type",
        values="Count",
        hole=0.55,
        color="Type",
        color_discrete_map={
            "Movie": "#E50914",
            "TV Show": "#777777"
        }
    )

    fig1.update_traces(
        textinfo="percent+label",
        textfont_size=12
    )

    fig1.update_layout(
        **common_layout,
        showlegend=False,
        annotations=[
            dict(
                text="NETFLIX",
                x=0.5,
                y=0.5,
                font_size=15,
                font_color="#E50914",
                showarrow=False
            )
        ]
    )

    st.plotly_chart(
        fig1,
        use_container_width=True,
        config={"displayModeBar": False}
    )

with right:
    st.markdown(
        '<div class="section-heading">● Top 10 Countries</div>',
        unsafe_allow_html=True
    )

    fig2 = px.bar(
        country_data,
        x="Count",
        y="Country",
        orientation="h",
        text="Count",
        color_discrete_sequence=["#E50914"]
    )

    fig2.update_traces(textposition="outside")

    fig2.update_layout(
        **common_layout,
        showlegend=False
    )

    st.plotly_chart(
        fig2,
        use_container_width=True,
        config={"displayModeBar": False}
    )

# SECOND CHART ROW
left, right = st.columns(2, gap="medium")

with left:
    st.markdown(
        '<div class="section-heading">★ Top 10 Genres</div>',
        unsafe_allow_html=True
    )

    fig3 = px.bar(
        genre_data,
        x="Count",
        y="Genre",
        orientation="h",
        text="Count",
        color_discrete_sequence=["#E50914"]
    )

    fig3.update_traces(textposition="outside")

    fig3.update_layout(
        **common_layout,
        showlegend=False
    )

    st.plotly_chart(
        fig3,
        use_container_width=True,
        config={"displayModeBar": False}
    )

with right:
    st.markdown(
        '<div class="section-heading">● Content Added by Year</div>',
        unsafe_allow_html=True
    )

    fig4 = px.area(
        year_data,
        x="Year",
        y="Count"
    )

    fig4.update_traces(
        line_color="#E50914",
        fillcolor="rgba(229,9,20,0.30)"
    )

    fig4.update_layout(**common_layout)

    st.plotly_chart(
        fig4,
        use_container_width=True,
        config={"displayModeBar": False}
    )

# SEARCH AND RECOMMENDATION SECTION
st.markdown("---")

search_col, recommend_col = st.columns(2, gap="medium")

with search_col:
    st.markdown(
        '<div class="section-heading">⌕ Find Your Favourite Content</div>',
        unsafe_allow_html=True
    )

    search_text = st.text_input(
        "Search title",
        placeholder="Enter a movie or TV show name...",
        key="title_search"
    )

    if search_text:
        results = df[
            df["title"].str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

        if not results.empty:
            st.dataframe(
                results[
                    ["title", "type", "release_year", "rating"]
                ].head(5),
                hide_index=True,
                use_container_width=True
            )
        else:
            st.warning("No matching content found.")

with recommend_col:
    st.markdown(
        '<div class="section-heading">★ Get Movie Recommendations</div>',
        unsafe_allow_html=True
    )

    movie_name = st.text_input(
        "Movie name",
        placeholder="Enter a movie or TV show name...",
        key="movie_recommend"
    )

    if st.button("★ Recommend", key="recommend_button"):

        matches = df[
            df["title"].str.lower() == movie_name.strip().lower()
        ]

        if matches.empty:
            st.warning("Title not found. Check the spelling.")
        else:
            # Build recommendation features
            features = (
                df["description"].fillna("") + " " +
                df["listed_in"].fillna("")
            )

            vectorizer = TfidfVectorizer(
                stop_words="english",
                max_features=5000
            )

            matrix = vectorizer.fit_transform(features)

            selected_index = matches.index[0]
            selected_position = df.index.get_loc(selected_index)

            selected_vector = matrix[selected_position]

            scores = cosine_similarity(
                selected_vector,
                matrix
            ).flatten()

            similar_indices = scores.argsort()[::-1]

            st.markdown("**Recommended titles:**")

            count = 0

            for index in similar_indices:
                if index == selected_position:
                    continue

                st.write(
                    f"🎬 {df.iloc[index]['title']} "
                    f"({df.iloc[index]['release_year']})"
                )

                count += 1

                if count == 5:
                    break

# FOOTER
st.markdown("""
<div style="
text-align:center;
border-top:2px solid #E50914;
padding:12px;
margin-top:10px;
color:#999999;
font-size:12px;
">
NETFLIX CONTENT ANALYTICS |
BUILT WITH PYTHON, PANDAS, PLOTLY & STREAMLIT
</div>
""", unsafe_allow_html=True)
