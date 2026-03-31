"""Streamlit frontend for the Met Museum self-tour curator demo."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.search import load_search_assets, run_search

st.set_page_config(page_title="Met Self-Tour Curator", layout="wide")


def render_artwork_card(artwork: dict[str, str | None]) -> None:
    st.markdown(f"**{artwork['title']}**")
    st.write(f"Artist: {artwork['artist']}")
    st.write(f"Date: {artwork['date']}")
    st.write(f"Medium: {artwork['medium']}")
    st.write(f"Culture: {artwork['culture']}")
    st.write(f"Department: {artwork['department']}")
    if artwork.get("object_url"):
        st.markdown(f"[View on Met website]({artwork['object_url']})")


def main() -> None:
    st.title("Met Museum Self-Tour Curator")
    st.write("Turn a natural-language idea into a clustered museum route through the Met collection.")

    try:
        assets = load_search_assets()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.code("python backend/embed.py", language="bash")
        st.info("Create the embedding files first, then restart Streamlit.")
        return

    sidebar = st.sidebar.container()

    with sidebar:
        st.header("Search Details")
        st.write(f"Artworks searched: {len(assets['metadata'])}")
        st.write("Clusters found: Run a query")
        st.write("Query embedding model:")
        st.caption("openai/clip-vit-base-patch32 + nomic-ai/nomic-embed-text-v1.5")

    query = st.text_input(
        "What would you like to explore?",
        placeholder="depictions of lions or art about love",
    )

    if st.button("Plan my tour", type="primary"):
        if not query.strip():
            st.warning("Enter a query to generate a tour.")
            return

        with st.spinner("Curating your museum route..."):
            result = run_search(query)

        sidebar.empty()
        with sidebar:
            st.header("Search Details")
            st.write(f"Artworks searched: {result['num_artworks_searched']}")
            st.write(f"Clusters found: {result['num_clusters']}")
            st.write("Query embedding model:")
            st.caption(result["query_model"])

        if not result["clusters"]:
            st.info("No artworks were found for that query.")
            return

        for cluster in result["clusters"]:
            artworks = cluster["artworks"]
            st.subheader(f"{cluster['label']} · {len(artworks)} artworks")
            for artwork in artworks:
                with st.container(border=True):
                    render_artwork_card(artwork)


if __name__ == "__main__":
    main()
