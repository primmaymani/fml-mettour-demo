"""Generate and cache joint embeddings for a sampled subset of Met artworks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import torch
from transformers import CLIPModel, CLIPTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "MetObjects.csv"
EMBEDDINGS_DIR = ROOT / "embeddings"
JOINT_PATH = EMBEDDINGS_DIR / "joint_embeddings.npy"
CLIP_PATH = EMBEDDINGS_DIR / "clip_embeddings.npy"
NOMIC_PATH = EMBEDDINGS_DIR / "nomic_embeddings.npy"
METADATA_PATH = EMBEDDINGS_DIR / "metadata.csv"

SAMPLE_SIZE = 300
RANDOM_SEED = 42

REQUIRED_COLUMNS = [
    "Object ID",
    "Object Name",
    "Title",
    "Artist Display Name",
    "Object Date",
    "Medium",
    "Classification",
    "Department",
]

OPTIONAL_COLUMNS = [
    "Is Public Domain",
    "Is Highlight",
    "Link Resource",
]

def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return matrix / norms


def load_and_prepare_metadata() -> pd.DataFrame:
    header_columns = pd.read_csv(DATA_PATH, nrows=0, low_memory=False).columns.tolist()
    usecols = REQUIRED_COLUMNS + [col for col in OPTIONAL_COLUMNS if col in header_columns]
    usecols = list(dict.fromkeys(usecols))

    df = pd.read_csv(DATA_PATH, usecols=usecols, low_memory=False)
    sampled = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=RANDOM_SEED).copy()
    cleaned = sampled.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    cleaned["embed_idx"] = np.arange(len(cleaned), dtype=int)
    print(f"Records remaining after cleaning: {len(cleaned)}")
    return cleaned


def build_document_text(row: pd.Series) -> str:
    artist = str(row.get("Artist Display Name", "")).strip()
    combined = (
        f"{str(row.get('Title', '')).strip()}. "
        f"{str(row.get('Object Name', '')).strip()}. "
        f"By {artist}. "
        f"{str(row.get('Medium', '')).strip()}. "
        f"{str(row.get('Classification', '')).strip()}. "
        f"{str(row.get('Department', '')).strip()}. "
        f"{str(row.get('Object Date', '')).strip()}"
    )
    return f"search_document: {combined}"


def build_clip_text(row: pd.Series) -> str:
    return (
        f"{str(row.get('Title', '')).strip()}. "
        f"{str(row.get('Object Name', '')).strip()}. "
        f"By {str(row.get('Artist Display Name', '')).strip()}. "
        f"{str(row.get('Medium', '')).strip()}. "
        f"{str(row.get('Classification', '')).strip()}. "
        f"{str(row.get('Department', '')).strip()}. "
        f"{str(row.get('Object Date', '')).strip()}"
    )


def encode_clip_texts(texts: list[str], tokenizer: CLIPTokenizerFast, model: CLIPModel) -> np.ndarray:
    batch = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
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
    return tensor.detach().cpu().numpy()


def main() -> None:
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    output_paths = [JOINT_PATH, CLIP_PATH, NOMIC_PATH, METADATA_PATH]
    if all(path.exists() for path in output_paths):
        print("Embeddings already exist. Skipping generation.")
        return

    metadata = load_and_prepare_metadata()
    if metadata.empty:
        raise ValueError("No rows remain after cleaning; cannot generate embeddings.")

    clip_texts = [build_clip_text(row) for _, row in metadata.iterrows()]
    nomic_texts = [build_document_text(row) for _, row in metadata.iterrows()]

    clip_tokenizer = CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()

    nomic_model = SentenceTransformer(
        "nomic-ai/nomic-embed-text-v1.5",
        trust_remote_code=True,
    )

    clip_embeddings = l2_normalize(encode_clip_texts(clip_texts, clip_tokenizer, clip_model).astype(np.float32))
    nomic_embeddings = l2_normalize(
        nomic_model.encode(
            nomic_texts,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)
    )

    joint_embeddings = l2_normalize(
        np.concatenate([clip_embeddings, nomic_embeddings], axis=1).astype(np.float32)
    )

    np.save(JOINT_PATH, joint_embeddings)
    np.save(CLIP_PATH, clip_embeddings)
    np.save(NOMIC_PATH, nomic_embeddings)
    metadata.to_csv(METADATA_PATH, index=False)
    print(f"Saved joint embeddings to {JOINT_PATH}")
    print(f"Saved CLIP embeddings to {CLIP_PATH}")
    print(f"Saved nomic embeddings to {NOMIC_PATH}")
    print(f"Saved metadata to {METADATA_PATH}")


if __name__ == "__main__":
    main()
