# Met Self-Tour Curator Demo

Simple end-to-end demo for exploring a sampled subset of the Met collection with
embedding retrieval, NumPy-only cosine search, NumPy-only k-means clustering,
and a Streamlit frontend.

## Project Layout

```text
fml-mettour-demo/
├── data/
│   └── MetObjects.csv        ← got from Kaggle // later replace with full dataset
├── embeddings/               ← create this folder, store .npy files here
├── ml/
│   ├── kmeans.py             ← k-means from scratch (numpy only, no sk.learn)
│   └── cosine_retrieval.py   ← cosine similarity from scratch (numpy only)
├── backend/
│   ├── embed.py              ← embedding generation script (run once offline)
│   └── search.py             ← query → retrieve → cluster → route
├── app/
│   └── main.py               ← Streamlit frontend (for demo)
├── eda.py 			← Exploratory analysis of dataset (to decide how to process data)
├── requirements.txt
└── README.md

```

## Setup

```bash
pip install -r requirements.txt
python backend/embed.py
streamlit run app/main.py
```

## Notes

- `backend/embed.py` samples 300 records with a fixed seed, drops rows missing
  the required metadata fields, and saves cached embeddings plus cleaned
  metadata to `embeddings/`.
- CLIP is used through its text encoder as a stand-in for image embeddings in
  this demo.
- Retrieval and clustering are implemented from scratch with NumPy in `ml/`.
