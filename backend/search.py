"""Search pipeline for the Met self-tour demo."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
import torch
from transformers import CLIPModel, CLIPTokenizerFast

from ml.cosine_retrieval import cosine_search
from ml.kmeans import KMeans

ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS_DIR = ROOT / "embeddings"
JOINT_PATH = EMBEDDINGS_DIR / "joint_embeddings.npy"
METADATA_PATH = EMBEDDINGS_DIR / "metadata.csv"

DEPARTMENT_ORDER = {
    "Greek and Roman Art": 1,
    "Egyptian Art": 2,
    "Ancient Near Eastern Art": 3,
    "Medieval Art": 4,
    "Arms and Armor": 5,
    "American Decorative Arts": 6,
    "American Wing": 7,
    "European Sculpture and Decorative Arts": 8,
    "European Paintings": 9,
    "Drawings and Prints": 10,
    "Photographs": 11,
    "Asian Art": 12,
    "Islamic Art": 13,
    "African Art": 14,
    "Musical Instruments": 15,
    "Modern and Contemporary Art": 16,
    "Costume Institute": 17,
    "Robert Lehman Collection": 18,
}

QUERY_MODEL_NAME = "openai/clip-vit-base-patch32 + nomic-ai/nomic-embed-text-v1.5"


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return matrix / norms


@st.cache_resource
def load_search_assets() -> dict[str, Any]:
    if not JOINT_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Embeddings not found. Run `python backend/embed.py` from the project root first."
        )

    clip_tokenizer = CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()
    nomic_model = SentenceTransformer(
        "nomic-ai/nomic-embed-text-v1.5",
        trust_remote_code=True,
    )

    return {
        "joint_embeddings": np.load(JOINT_PATH),
        "metadata": pd.read_csv(METADATA_PATH),
        "clip_tokenizer": clip_tokenizer,
        "clip_model": clip_model,
        "nomic_model": nomic_model,
    }


def _encode_clip_query(text: str, tokenizer: CLIPTokenizerFast, model: CLIPModel) -> np.ndarray:
    batch = tokenizer([text], padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        features = model.get_text_features(**batch)
        if hasattr(features, "detach"):
            tensor = features
        elif hasattr(features, "pooler_output"):
            tensor = features.pooler_output
        elif isinstance(features, tuple) and features:
            tensor = features[0]
        else:
            raise TypeError(f"Unexpected CLIP text feature output type: {type(features)!r}")
    return tensor.detach().cpu().numpy().astype(np.float32)


def _build_query_embedding(query: str, assets: dict[str, Any]) -> np.ndarray:
    prefixed_query = f"search_query: {query.strip()}"
    clip_embedding = _l2_normalize(
        _encode_clip_query(prefixed_query, assets["clip_tokenizer"], assets["clip_model"])
    )
    nomic_embedding = _l2_normalize(
        assets["nomic_model"].encode(
            [prefixed_query],
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
    )
    joint_embedding = np.concatenate([clip_embedding, nomic_embedding], axis=1).astype(np.float32)
    return _l2_normalize(joint_embedding)[0]


def _department_rank(department: str) -> int:
    return DEPARTMENT_ORDER.get(department, len(DEPARTMENT_ORDER) + 999)


def _row_to_artwork(row: pd.Series) -> dict[str, Any]:
    object_url = row.get("Link Resource")
    if pd.isna(object_url):
        object_url = None

    return {
        "title": row.get("Title", ""),
        "artist": row.get("Artist Display Name", ""),
        "date": row.get("Object Date", ""),
        "medium": row.get("Medium", ""),
        "culture": row.get("Culture", ""),
        "department": row.get("Department", ""),
        "object_url": object_url,
    }


def _cluster_centroid_department(cluster_df: pd.DataFrame) -> str:
    departments = [dept for dept in cluster_df["Department"].tolist() if isinstance(dept, str) and dept.strip()]
    if not departments:
        return "Unknown Department"
    return Counter(departments).most_common(1)[0][0]


def run_search(query: str) -> dict[str, Any]:
    assets = load_search_assets()
    metadata = assets["metadata"]
    joint_embeddings = assets["joint_embeddings"]

    query_embedding = _build_query_embedding(query, assets)
    top_indices = cosine_search(query_embedding, joint_embeddings, top_k=50)
    retrieved_df = metadata.iloc[top_indices].copy()
    retrieved_embeddings = joint_embeddings[top_indices]

    if retrieved_df.empty:
        return {
            "clusters": [],
            "raw_results": [],
            "num_artworks_searched": int(len(metadata)),
            "num_clusters": 0,
            "query_model": QUERY_MODEL_NAME,
        }

    k = 3 if len(retrieved_df) >= 30 else 2
    kmeans = KMeans(k=k, random_state=42).fit(retrieved_embeddings)
    retrieved_df["cluster"] = kmeans.labels_

    clusters_with_order: list[tuple[int, str, list[dict[str, Any]]]] = []
    for cluster_id in sorted(retrieved_df["cluster"].unique()):
        cluster_df = retrieved_df[retrieved_df["cluster"] == cluster_id].copy()
        centroid_department = _cluster_centroid_department(cluster_df)
        cluster_df["department_order"] = cluster_df["Department"].map(_department_rank)
        cluster_df = cluster_df.sort_values(
            by=["department_order", "Department", "Title"],
            ascending=[True, True, True],
        )
        clusters_with_order.append(
            (
                _department_rank(centroid_department),
                centroid_department,
                [_row_to_artwork(row) for _, row in cluster_df.iterrows()],
            )
        )

    clusters_with_order.sort(key=lambda item: (item[0], item[1]))
    clusters = [
        {
            "label": f"Stop {idx} - {centroid_department}",
            "centroid_department": centroid_department,
            "artworks": artworks,
        }
        for idx, (_, centroid_department, artworks) in enumerate(clusters_with_order, start=1)
    ]

    raw_results = [_row_to_artwork(row) for _, row in retrieved_df.iterrows()]
    return {
        "clusters": clusters,
        "raw_results": raw_results,
        "num_artworks_searched": int(len(metadata)),
        "num_clusters": len(clusters),
        "query_model": QUERY_MODEL_NAME,
    }
