import asyncio
from typing import List, Dict

import torch
from sentence_transformers import SentenceTransformer


class SBERTEmbedder:
    """Async-friendly embedding service for clinical text chunks using SBERT."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if torch.cuda.is_available():
            device = 'cuda'
        elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'

            # Load the model on the selected device
        self.model = SentenceTransformer(model_name, device=device)

    async def generate_embeddings(self, chunks: List[Dict]) -> List[Dict]:
        """
        Generate embeddings for a list of pipeline-style chunks.

        Args:
            chunks: List of dictionaries, each containing at least:
                    {
                        "metadata": ...,
                        "content": ...
                    }

        Returns:
            List of dictionaries in format:
            [
                {"id": <chunk_id>, "embedding": <vector>, "metadata": <chunk_metadata>},
                ...
            ]
        """
        print(f"[Embed] generate_embeddings | chunks={len(chunks)}")
        texts = [chunk["content"] for chunk in chunks]
        embeddings = await asyncio.to_thread(
            self.model.encode, texts, convert_to_numpy=True, show_progress_bar=False
        )
        embeddings = embeddings.tolist()
        if embeddings:
            print(f"[Embed] embedding_dim={len(embeddings[0])}")

        # Return in pipeline-compatible format
        result = []
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.get("id", f"chunk_{i}")
            # Ensure essential identifiers are present in metadata for vector store filtering
            merged_metadata: Dict = {
                **chunk.get("metadata", {}),
                "document_id": chunk.get("document_id"),
                "chunk_index": chunk.get("chunk_index")
            }
            result.append({
                "id": chunk_id,
                "embedding": embeddings[i],
                "content": chunk["content"],
                "metadata": merged_metadata
            })
        print(f"[Embed] generated={len(result)} embeddings")
        return result

    def generate_embeddings_sync(self, chunks: List[Dict]) -> List[Dict]:
        """
        Synchronous wrapper for non-async code.
        """
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False).tolist()

        result = []
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.get("id", f"chunk_{i}")
            merged_metadata: Dict = {
                **chunk.get("metadata", {}),
                "document_id": chunk.get("document_id"),
                "chunk_index": chunk.get("chunk_index")
            }
            result.append({
                "id": chunk_id,
                "embedding": embeddings[i],
                "content": chunk["content"],
                "metadata": merged_metadata
            })
        return result
