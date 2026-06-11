import pandas as pd
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import uuid

print("Loading data...")
df = pd.read_csv("startups.csv")
df = df.dropna(subset=["description"])
df["description"] = df["description"].str.strip()
df = df[df["description"] != ""]

print(f"Embedding {len(df)} startups...")

ef = SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="startups",
    embedding_function=ef,
    metadata={"hnsw:space": "cosine"}
)

# Add in batches of 500
batch_size = 500
for i in range(0, len(df), batch_size):
    batch = df.iloc[i:i+batch_size]
    collection.add(
        ids=[str(uuid.uuid4()) for _ in range(len(batch))],
        documents=batch["description"].tolist(),
        metadatas=[{
            "name": str(row["name"]),
            "category": str(row["category"]) if pd.notna(row["category"]) else "",
            "source": str(row["source"])
        } for _, row in batch.iterrows()]
    )
    print(f"Embedded {min(i+batch_size, len(df))}/{len(df)}")

print("Done! Chroma DB saved.")