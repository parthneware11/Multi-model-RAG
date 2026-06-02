import faiss
import numpy as np
import pickle
import os


class VectorStore:
    def __init__(self, dim=384, index_path="faiss.index", meta_path="metadata.pkl"):
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path

        # Load existing index if exists
        if os.path.exists(index_path) and os.path.exists(meta_path):
            print("Loading existing FAISS index...")
            self.index = faiss.read_index(index_path)
            with open(meta_path, "rb") as f:
                self.metadata = pickle.load(f)
        else:
            print("Creating new FAISS index...")
            self.index = faiss.IndexFlatL2(dim)
            self.metadata = []

    # -------------------------
    # Add embedding
    # -------------------------
    def add(self, embedding, meta):
        embedding = np.array(embedding).astype("float32")

        if embedding.shape[0] != self.dim:
            raise ValueError(
                f"Embedding dimension mismatch. Expected {self.dim}, got {embedding.shape[0]}"
            )

        self.index.add(np.expand_dims(embedding, axis=0))
        self.metadata.append(meta)

    # -------------------------
    # Search
    # -------------------------
    def search(self, query_embedding, k=5):

        if self.index.ntotal == 0:
            print("FAISS index is empty.")
            return []

        query_embedding = np.array(query_embedding).astype("float32")

        if query_embedding.shape[0] != self.dim:
            raise ValueError(
                f"Query embedding dimension mismatch. Expected {self.dim}, got {query_embedding.shape[0]}"
            )

        D, I = self.index.search(np.expand_dims(query_embedding, axis=0), k)

        results = []
        for idx in I[0]:
            if 0 <= idx < len(self.metadata):
                results.append(self.metadata[idx])

        return results

    # -------------------------
    # Save index
    # -------------------------
    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print("Index saved successfully.")
