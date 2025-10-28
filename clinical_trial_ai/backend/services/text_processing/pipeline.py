import uuid
from pathlib import Path
from typing import List, Dict, Any

from clinical_trial_ai.backend.services.text_processing.preprocessing import ClinicalTextProcessor
from clinical_trial_ai.backend.services.embeddings.sbert_embed import SBERTEmbedder
from clinical_trial_ai.backend.services.vector_db.chroma_store import ChromaVectorStore
from clinical_trial_ai.backend.services.data_collection.user_uploads import FileUploadCollector


class FileProcessingPipeline:
    """End-to-end pipeline for processing uploaded files into the vector database."""

    def __init__(self,
                 text_processor: ClinicalTextProcessor,
                 embedder: SBERTEmbedder,
                 vector_store: ChromaVectorStore):
        self.text_processor = text_processor
        self.embedder = embedder
        self.vector_store = vector_store
        self.collector = FileUploadCollector()

    async def process_file(self, file_path: Path) -> str:
        """
        Full pipeline for a single file:
        - Collect content + metadata
        - Chunk + embed
        - Store in vector DB
        """
        # Step 1: Collect file content + metadata
        collected = self.collector.collect(file_path)
        content = collected["content"]
        metadata = collected["metadata"]

        # Step 2: Normalize content into plain text
        if isinstance(content, list):
            content_text = "\n".join([str(row) for row in content])
        elif isinstance(content, dict):
            content_text = "\n".join([str(v) for v in content.values()])
        else:
            content_text = str(content)

        # Step 3: Create document dict
        document = {
            "id": str(uuid.uuid4()),
            "title": metadata.get("file_name", "Untitled"),
            "source": "file_upload",
            "document_type": metadata.get("type", "unknown"),
            "content": content_text,
            "metadata": metadata,
            "processing_status": "RAW"
        }

        # Step 4: Chunk document
        processed = self.text_processor.process_text(content_text, doc_id=doc_id)
        chunks: List[Dict[str, Any]] = processed["chunks"]

        # Step 7: Generate embeddings
        embeddings = await self.embedder.generate_embeddings(chunks)

        # Step 6: Store in vector DB
        await self.vector_store.store_embeddings(embeddings)

        return doc_id
