from typing import List, Dict, Any, Tuple
from datetime import datetime
import os
import chromadb
from chromadb.config import Settings


class ChromaVectorStore:
    """
    ChromaDB vector store with separate READ and WRITE collections.
    - Reads from a prebuilt embeddings store (CHROMA_READ_PATH)
    - Writes new uploads to a write store (CHROMA_WRITE_PATH)
    """

    def __init__(self, persistence_path: str = "./data/chroma", collection_name: str = "clinical_embeddings"):
        # Resolve collection name and paths
        resolved_collection = os.getenv("VECTORDB_COLLECTION", collection_name)
        single_path = os.getenv("CHROMA_PERSIST_PATH", persistence_path)
        resolved_read_path = os.getenv("CHROMA_READ_PATH", single_path)
        resolved_write_path = os.getenv("CHROMA_WRITE_PATH", single_path)

        # Initialize read client
        try:
            self.read_client = chromadb.PersistentClient(path=resolved_read_path)
        except Exception:
            self.read_client = chromadb.Client()

        # Initialize write client
        try:
            self.write_client = chromadb.PersistentClient(path=resolved_write_path)
        except Exception:
            self.write_client = chromadb.Client()

        # Collections (may point to same path)
        self.read_collection = self.read_client.get_or_create_collection(
            name=resolved_collection,
            metadata={"description": "Clinical documents embeddings (READ)"}
        )
        self.write_collection = self.write_client.get_or_create_collection(
            name=resolved_collection,
            metadata={"description": "Clinical documents embeddings (WRITE)"}
        )
        print(
            f"[Vector] Chroma READY | read='{resolved_read_path}' write='{resolved_write_path}' name='{resolved_collection}'"
        )

    async def store_embeddings(self, embeddings: List[Dict[str, Any]]) -> bool:
        """Store pipeline-compatible embeddings in ChromaDB."""
        try:
            print(f"[Vector] store_embeddings | count={len(embeddings)}")
            ids = [e["id"] for e in embeddings]
            vectors = [e["embedding"] for e in embeddings]
            metadatas = [
                {k: str(v) if not isinstance(v, (str, int, float, bool)) else v
                 for k, v in e["metadata"].items()}
                for e in embeddings
            ]
            # Store the actual chunk content as the document
            documents = [e.get("content", "") for e in embeddings]

            self.write_collection.add(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas
            )
            print(f"[Vector] stored | ids={len(ids)}")
            return True
        except Exception as e:
            print(f"Error storing embeddings: {e}")
            return False

    async def similarity_search(self, query_embedding: List[float], top_k: int = 5,
                                filters: Dict[str, Any] = None, similarity_threshold: float = 0.0
                                ) -> List[Tuple[Dict[str, Any], float]]:
        """Perform similarity search against stored embeddings."""
        filters = {k: str(v) for k, v in (filters or {}).items()}
        print(f"[Vector] similarity_search | top_k={top_k} | filters={filters}")

        def run_query(col):
            try:
                return col.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    where=filters if filters else None,
                    include=["distances", "metadatas", "documents"]
                )
            except Exception:
                return {}

        results_read = run_query(self.read_collection)
        results_write = run_query(self.write_collection)

        def to_pairs(results):
            pairs: List[Tuple[Dict[str, Any], float]] = []
            if results.get("ids") and results["ids"][0]:
                for i, chunk_id in enumerate(results["ids"][0]):
                    distance = results["distances"][0][i]
                    similarity = max(0.0, min(1.0, 1.0 - float(distance)))
                    if similarity < similarity_threshold:
                        continue
                    metadata = results.get("metadatas", [[{}]])[0][i] or {}
                    document = results.get("documents", [[""]])[0][i]
                    metadata = {**metadata, "id": chunk_id, "content": document}
                    pairs.append((metadata, similarity))
            return pairs

        combined = to_pairs(results_read) + to_pairs(results_write)
        best_by_id: Dict[str, Tuple[Dict[str, Any], float]] = {}
        for meta, score in combined:
            cid = meta.get("id")
            if cid not in best_by_id or score > best_by_id[cid][1]:
                best_by_id[cid] = (meta, score)
        deduped = sorted(best_by_id.values(), key=lambda x: x[1], reverse=True)[:top_k]
        print(f"[Vector] similarity_results | returned={len(deduped)}")

        return deduped

    async def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents using text query (convenience method)."""
        try:
            print(f"[Vector] search_text | top_k={top_k} | query='{query[:80]}'")
            def run_text_query(col):
                try:
                    return col.query(
                        query_texts=[query],
                        n_results=top_k,
                        include=["distances", "metadatas", "documents"]
                    )
                except Exception:
                    return {}

            results_read = run_text_query(self.read_collection)
            results_write = run_text_query(self.write_collection)

            def to_items(results):
                items: List[Dict[str, Any]] = []
                if results.get("ids") and results["ids"][0]:
                    for i, chunk_id in enumerate(results["ids"][0]):
                        distance = results["distances"][0][i]
                        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
                        metadata = results.get("metadatas", [[{}]])[0][i] or {}
                        document = results.get("documents", [[""]])[0][i]
                        items.append({
                            "id": chunk_id,
                            "content": document,
                            "metadata": metadata,
                            "similarity_score": similarity
                        })
                return items

            combined = to_items(results_read) + to_items(results_write)
            best: Dict[str, Dict[str, Any]] = {}
            for item in combined:
                cid = item["id"]
                if cid not in best or item["similarity_score"] > best[cid]["similarity_score"]:
                    best[cid] = item
            return sorted(best.values(), key=lambda x: x["similarity_score"], reverse=True)[:top_k]
        except Exception as e:
            print(f"Error in search: {e}")
            return []

    async def get_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a specific document (by doc_id)."""
        try:
            print(f"[Vector] get_chunks | document_id={document_id}")
            def run_get(col):
                try:
                    return col.get(
                        where={"document_id": document_id},
                        include=["embeddings", "metadatas", "documents"]
                    )
                except Exception:
                    return {}

            results_read = run_get(self.read_collection)
            results_write = run_get(self.write_collection)

            chunks: List[Dict[str, Any]] = []
            for results in (results_read, results_write):
                if results.get("ids"):
                    for i, chunk_id in enumerate(results["ids"]):
                        chunks.append({
                            "id": chunk_id,
                            "content": results["documents"][i],
                            "metadata": results["metadatas"][i],
                            "embedding": (results.get("embeddings") or [None])[i]
                        })

            print(f"[Vector] get_chunks | returned={len(chunks)}")
            return chunks
        except Exception as e:
            print(f"Error getting chunks: {e}")
            return []

    async def get_any_chunks(self, top_k: int = 5) -> List[Dict[str, Any]]:
        """Get up to top_k arbitrary chunks from the collection (for generic queries)."""
        try:
            print(f"[Vector] get_any_chunks | top_k={top_k}")
            results_read = self.read_collection.get(include=["documents", "metadatas", "ids"]) or {}
            results_write = self.write_collection.get(include=["documents", "metadatas", "ids"]) or {}
            chunks: List[Dict[str, Any]] = []
            for results in (results_read, results_write):
                if results.get("ids"):
                    for i, chunk_id in enumerate(results["ids"]):
                        if len(chunks) >= top_k:
                            break
                        chunks.append({
                            "id": chunk_id,
                            "content": results["documents"][i],
                            "metadata": results["metadatas"][i]
                        })
            print(f"[Vector] get_any_chunks | returned={len(chunks)}")
            return chunks
        except Exception as e:
            print(f"Error get_any_chunks: {e}")
            return []

    async def delete_document(self, document_id: str) -> bool:
        """Delete all embeddings for a given document ID."""
        try:
            print(f"[Vector] delete_document | document_id={document_id}")
            # Only delete from write collection
            results = self.write_collection.get(where={"document_id": document_id})
            if results.get("ids"):
                self.write_collection.delete(ids=results["ids"])
                print(f"[Vector] delete_document | deleted={len(results['ids'])}")
            return True
        except Exception as e:
            print(f"Error deleting document: {e}")
            return False

    async def get_collection_stats(self) -> Dict[str, Any]:
        """Return basic collection stats."""
        try:
            count = 0
            try:
                count += self.read_collection.count()
            except Exception:
                pass
            try:
                count += self.write_collection.count()
            except Exception:
                pass
            return {
                "total_chunks": count,
                "last_updated": datetime.now().isoformat()
            }
        except Exception:
            return {}

    async def get_document_count(self) -> int:
        """Return number of documents/chunks in collection."""
        try:
            total = 0
            try:
                total += self.read_collection.count()
            except Exception:
                pass
            try:
                total += self.write_collection.count()
            except Exception:
                pass
            return total
        except Exception:
            return 0
