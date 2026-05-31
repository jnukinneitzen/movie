import streamlit as st
import pickle
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity

# Configure browser layout window
st.set_page_config(page_title="Cinematic Discovery Engine", layout="wide")

st.markdown(
    """
    <style>
      .main .block-container { padding-top: 2rem; padding-left: 3rem; padding-right: 3rem; max-width: 1200px; margin: auto; }
      h1 { text-align: center !important; font-size: 3rem !important; letter-spacing: 0.04em; margin-bottom: 0.3rem !important; }
      .subtitle { color: #4b5563; text-align: center; font-size: 1rem; margin-bottom: 2rem; }
      .stTextInput>div>div>input { border-radius: 16px !important; border: 1px solid #d1d5db !important; padding: 1rem 1.1rem !important; font-size: 1rem !important; background: #f9fafb !important; color: #111827 !important; }
      .stTextInput>div>div>input::placeholder { color: #6b7280 !important; }
      .stButton>button { border-radius: 12px !important; background-color: #111827 !important; color: #ffffff !important; font-weight: 600; padding: 0.8rem 1.3rem !important; }
      .stButton>button:hover { background-color: #1f2937 !important; }
      .card-grid { display: flex; flex-wrap: wrap; gap: 1rem; justify-content: space-between; }
      .card { position: relative; width: 100%; border-radius: 18px; overflow: hidden; background: #ffffff; box-shadow: 0 18px 45px rgba(15, 23, 42, 0.1); transition: transform .2s ease, box-shadow .2s ease; }
      .card:hover { transform: translateY(-4px); box-shadow: 0 24px 60px rgba(15, 23, 42, 0.18); }
      .card-image img { width: 100%; display: block; }
      .card-body { padding: 1rem; }
      .card-title { font-size: 1rem; font-weight: 700; margin-bottom: 0.35rem; color: #111827; }
      .card-meta { color: #6b7280; font-size: 0.85rem; line-height: 1.4; margin-bottom: 0.65rem; }
      .watch-provider { display: inline-block; background: #f3f4f6; color: #111827; font-size: 0.82rem; font-weight: 600; border-radius: 999px; padding: 0.35rem 0.7rem; }
      .card-hover { position: absolute; inset: 0; background: rgba(17, 24, 39, 0.92); color: #f9fafb; opacity: 0; transition: opacity .18s ease; padding: 1.25rem; display: flex; flex-direction: column; justify-content: center; }
      .card:hover .card-hover { opacity: 1; }
      .card-hover strong { font-size: 0.95rem; margin-bottom: 0.65rem; display: block; }
      .card-hover div { margin-bottom: 0.45rem; font-size: 0.92rem; }
      .trending-header { margin-top: 2.25rem; margin-bottom: 1rem; font-size: 1.5rem; font-weight: 700; color: #111827; }
      .stDivider { margin: 2rem 0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

API_KEY = "8265bd1679663a7ea12ac168da84d2e8"
FALLBACK_POSTER = "https://images.unsplash.com/photo-1594322436404-5a0526db4d13?q=80&w=500"

# --- TMDB Image Fetching Engine ---
def fetch_poster(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            poster_path = data.get('poster_path')
            if poster_path:
                return f"https://image.tmdb.org/t/p/w500{poster_path}"
        return FALLBACK_POSTER
    except requests.RequestException:
        return FALLBACK_POSTER

@st.cache_resource
def load_application_assets():
    df = pickle.load(open("movies_df.pkl", "rb"))
    indices_map = pickle.load(open("indices.pkl", "rb"))
    vectorizer = pickle.load(open("tfidf.pkl", "rb"))
    matrix = pickle.load(open("tfidf_matrix.pkl", "rb"))
    return df, indices_map, vectorizer, matrix

@st.cache_data(ttl=3600)
def fetch_trending_movies(limit=50):
    trending_movies = []
    page = 1
    while len(trending_movies) < limit and page <= 3:
        url = f"https://api.themoviedb.org/3/trending/movie/day?api_key={API_KEY}&page={page}"
        try:
            response = requests.get(url, timeout=5)
            if response.status_code != 200:
                break
            data = response.json()
            trending_movies.extend(data.get('results', []))
            page += 1
        except requests.RequestException:
            break
    return trending_movies[:limit]


def get_watch_providers(provider_data):
    if not provider_data:
        return "Not available"

    search_order = ["US", "IN", "GB", "CA", "AU"]
    for region in search_order:
        region_info = provider_data.get(region)
        if not region_info:
            continue
        provider_names = []
        for group in ["flatrate", "ads", "rent", "buy", "free"]:
            for item in region_info.get(group, []):
                provider_names.append(item.get('provider_name'))
        if provider_names:
            return ", ".join(dict.fromkeys(provider_names))
    return "Not available"


@st.cache_data(ttl=3600)
def fetch_item_details(media_type, item_id):
    endpoint = "movie" if media_type == "movie" else "tv"
    url = f"https://api.themoviedb.org/3/{endpoint}/{item_id}?api_key={API_KEY}&append_to_response=watch/providers,external_ids"
    try:
        response = requests.get(url, timeout=5)
        if response.status_code != 200:
            return {}
        data = response.json()
        metadata = {
            'id': item_id,
            'title': data.get('title') or data.get('name'),
            'poster_path': data.get('poster_path'),
            'year': (data.get('release_date') or data.get('first_air_date') or '')[:4],
            'vote_average': data.get('vote_average'),
            'imdb_id': data.get('external_ids', {}).get('imdb_id'),
            'providers': get_watch_providers(data.get('watch/providers', {}).get('results', {})),
            'media_type': media_type,
        }
        return metadata
    except requests.RequestException:
        return {}


@st.cache_data(ttl=3600)
def fetch_trending_items(media_type, limit=5):
    trending = []
    page = 1
    while len(trending) < limit and page <= 2:
        url = f"https://api.themoviedb.org/3/trending/{media_type}/day?api_key={API_KEY}&page={page}"
        try:
            response = requests.get(url, timeout=5)
            if response.status_code != 200:
                break
            data = response.json()
            trending.extend(data.get('results', []))
            page += 1
        except requests.RequestException:
            break

    items = []
    for item in trending[:limit]:
        details = fetch_item_details(media_type, item.get('id'))
        if details:
            items.append(details)
    return items


movies_df, indices, tfidf, tfidf_matrix = load_application_assets()

# --- Core Recommendation Engine ---
def get_closest_title(query):
    normalized = query.strip().lower()
    if normalized in indices.index:
        return query

    exact = movies_df[movies_df['title'].str.lower() == normalized]
    if not exact.empty:
        return exact.iloc[0]['title']

    partial = movies_df[movies_df['title'].str.contains(query, case=False, na=False)]
    if not partial.empty:
        return partial.iloc[0]['title']

    return None


def recommend_hybrid_pool(title, n=10, pool_size=30):
    if title not in indices.index:
        return None

    idx = indices[title]
    if isinstance(idx, pd.Series):
        idx = idx.iloc[0]

    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    similar_indices = sim_scores.argsort()[-(pool_size + 1):-1][::-1]
    candidate_pool = movies_df.iloc[similar_indices].copy()
    ranked_results = candidate_pool.sort_values(by='score', ascending=False)
    return ranked_results.head(n)


# Helper to render HTML cards with hover rating details

def render_card_html(item, custom_score=None):
    title = item.get('title') or item.get('name', 'Untitled')
    poster_url = item.get('poster_path') or FALLBACK_POSTER
    if poster_url.startswith('/'):
        poster_url = f"https://image.tmdb.org/t/p/w300{poster_url}"
    year = item.get('year', '')
    providers = item.get('providers', 'Not available')
    vote_average = item.get('vote_average')
    imdb_id = item.get('imdb_id') or 'N/A'
    tmdb_rating = f"{vote_average:.1f}/10" if vote_average is not None else "N/A"
    our_score = f"{custom_score:.2f}" if custom_score is not None else "N/A"

    return f"""
    <div class='card'>
      <div class='card-image'><img src='{poster_url}' alt='{title}'></div>
      <div class='card-body'>
        <div class='card-title'>{title}</div>
        <div class='card-meta'>{year}</div>
        <div class='watch-provider'>Where to watch: {providers}</div>
      </div>
      <div class='card-hover'>
        <strong>Rating summary</strong>
        <div>TMDB: {tmdb_rating}</div>
        <div>IMDB: {imdb_id}</div>
        <div>Our score: {our_score}</div>
      </div>
    </div>
    """


# --- User Interface ---
st.markdown("<h1>Cinematic Discovery Engine</h1>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>A refined recommendation experience that combines contextual similarity with quality ranking.</div>",
    unsafe_allow_html=True,
)

with st.container():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        movie_query = st.text_input("Enter a movie title", placeholder="Type a movie name and press Discover", key="movie_query")
        search_button = st.button("Discover Recommendations")

results = None
recommendations_visible = False
recommendation_error = None

if search_button:
    if not movie_query.strip():
        recommendation_error = "Please enter a movie name in the search bar."
    else:
        matched_title = get_closest_title(movie_query)
        if matched_title is None:
            recommendation_error = "No matching movie found. Try a different title."
        else:
            with st.spinner("Preparing your recommendations..."):
                results = recommend_hybrid_pool(matched_title, n=10, pool_size=30)

            if results is None or results.empty:
                recommendation_error = "Could not generate recommendations for that title."
            else:
                recommendations_visible = True
                st.success(f"Top 10 recommendations based on: {matched_title}")
                st.write("")
                
                movie_items = list(results.iterrows())
                for row_offset in range(2):
                    cols = st.columns(5)
                    for col_index in range(5):
                        idx = row_offset * 5 + col_index
                        if idx < len(movie_items):
                            _, row = movie_items[idx]
                            with cols[col_index]:
                                poster_url = fetch_poster(row['id'])
                                item_data = {
                                    'title': row['title'],
                                    'poster_path': poster_url,
                                    'year': row.get('year', ''),
                                    'vote_average': None,
                                    'imdb_id': None,
                                    'providers': 'N/A',
                                }
                                st.markdown(
                                    render_card_html(item_data, custom_score=row['score']),
                                    unsafe_allow_html=True,
                                )

if recommendation_error:
    st.error(recommendation_error)

show_trending = not recommendations_visible

if show_trending:
    trending_movies = fetch_trending_items('movie', limit=5)
    trending_shows = fetch_trending_items('tv', limit=5)

    st.markdown("<div class='trending-header'>Trending Movies</div>", unsafe_allow_html=True)
    cols = st.columns(5)
    for idx, item in enumerate(trending_movies):
        with cols[idx]:
            st.markdown(render_card_html(item, custom_score=None), unsafe_allow_html=True)

    st.markdown("<div class='trending-header'>Trending Shows</div>", unsafe_allow_html=True)
    cols = st.columns(5)
    for idx, item in enumerate(trending_shows):
        with cols[idx]:
            st.markdown(render_card_html(item, custom_score=None), unsafe_allow_html=True)


