from __future__ import annotations

from typing import List, Dict, Any, Tuple
from pathlib import Path
import os
import pickle

import numpy as np

try:
    import faiss  # type: ignore
except Exception as e:  # pragma: no cover
    faiss = None


class FaissVectorStore:
    """
    Lightweight FAISS retriever that loads one or more indexes from a directory.

    Expected files per index:
    - *.index: FAISS index file
    - *.pkl:   Python pickle with a list of chunk dicts in the same order as the vectors
               Each dict should include at least: {"id", "content", "metadata"}
    """

    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.index_entries: List[Tuple[Any, List[Dict[str, Any]]]] = []
        self._load_indexes()

    def is_available(self) -> bool:
        return faiss is not None and len(self.index_entries) > 0

    def _load_indexes(self) -> None:
        if faiss is None:
            return
        if not self.base_dir.exists():
            return

        # First, try to load merged index if it exists
        merged_index_path = self.base_dir / "merged.index"
        merged_pkl_path = self.base_dir / "merged.pkl"
        
        if merged_index_path.exists() and merged_pkl_path.exists():
            try:
                index = faiss.read_index(str(merged_index_path))
                with open(merged_pkl_path, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, list):
                    self.index_entries.append((index, data))
                    print(f"[FAISS] Loaded merged index with {index.ntotal} vectors and {len(data)} documents")
                    return
            except Exception as e:
                print(f"[FAISS] Failed to load merged index: {e}")

        # Fallback to individual indexes
        index_files = sorted(self.base_dir.glob("*.index"))
        for index_path in index_files:
            # Skip merged index as we already tried it
            if index_path.name == "merged.index":
                continue
                
            # Try to find a matching pkl with the same stem prefix
            candidates = list(self.base_dir.glob(f"{index_path.stem}*.pkl"))
            if not candidates:
                continue
            pkl_path = candidates[0]
            try:
                index = faiss.read_index(str(index_path))
                with open(pkl_path, "rb") as f:
                    data = pickle.load(f)
                if not isinstance(data, list):
                    continue
                self.index_entries.append((index, data))
            except Exception:
                continue

    async def search_by_vector(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        if not self.is_available():
            return []
        try:
            vec = np.array([query_embedding], dtype="float32")
        except Exception:
            return []

        combined: List[Tuple[Dict[str, Any], float]] = []
        
        for i, (index, data) in enumerate(self.index_entries):
            try:
                distances, indices = index.search(vec, top_k)
                
                if indices is None or len(indices) == 0:
                    continue
                    
                for rank, idx in enumerate(indices[0]):
                    if idx < 0 or idx >= len(data):
                        continue
                    # Convert L2 distance to a bounded similarity proxy
                    dist = float(distances[0][rank]) if distances is not None else 0.0
                    similarity = 1.0 / (1.0 + max(dist, 0.0))
                    chunk = data[idx]
                    
                    # Handle both string and dict data formats
                    if isinstance(chunk, str):
                        meta = {
                            "id": f"faiss_{i}_{idx}",
                            "content": chunk,
                            "document_id": f"faiss_{i}",
                            "chunk_index": int(idx)  # Convert numpy.int64 to int
                        }
                    else:
                        meta = {
                            **(chunk.get("metadata", {}) or {}),
                            "id": chunk.get("id", f"faiss_{i}_{idx}"),
                            "content": chunk.get("content", ""),
                        }
                    
                    combined.append((meta, similarity))
            except Exception:
                continue

        # Deduplicate by id keeping best score
        best: Dict[str, Tuple[Dict[str, Any], float]] = {}
        for meta, score in combined:
            cid = meta.get("id")
            if cid not in best or score > best[cid][1]:
                best[cid] = (meta, score)

        # Return top_k across all indexes
        return sorted(best.values(), key=lambda x: x[1], reverse=True)[:top_k]


