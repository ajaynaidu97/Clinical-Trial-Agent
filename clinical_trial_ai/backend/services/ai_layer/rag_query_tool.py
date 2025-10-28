from typing import List, Dict, Any, Optional
import os
from clinical_trial_ai.backend.services.embeddings.sbert_embed import SBERTEmbedder
from clinical_trial_ai.backend.services.vector_db.chroma_store import ChromaVectorStore
from clinical_trial_ai.backend.services.vector_db.faiss_store import FaissVectorStore
from clinical_trial_ai.backend.services.ai_layer.search_tool import SearchTool
from clinical_trial_ai.backend.services.ai_layer.summary_tool import SummaryTool
from clinical_trial_ai.backend.services.ai_layer.reasoning_tool import ReasoningTool
from clinical_trial_ai.backend.services.ai_layer.llm_service import LLMService
from clinical_trial_ai.backend.services.data_collection.api_data import APIFetchCollector


class RAGQueryHandler:
    """
    Handles RAG (Retrieval-Augmented Generation) queries for clinical trial documents.
    Integrates user-uploaded data (via ChromaDB) with external APIs when needed.
    """

    def __init__(
        self,
        embedder: SBERTEmbedder,
        vector_store: ChromaVectorStore,
        search_tool: SearchTool,
        summary_tool: SummaryTool,
        reasoning_tool: ReasoningTool,
        api_fetcher: Optional[APIFetchCollector] = None,
        llm_service: Optional[LLMService] = None,
        faiss_store: Optional[FaissVectorStore] = None
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.search_tool = search_tool
        self.summary_tool = summary_tool
        self.reasoning_tool = reasoning_tool
        self.llm_service = llm_service or LLMService()
        self.api_fetcher = api_fetcher or APIFetchCollector()
        # Optional FAISS store for additional retrieval
        embeddings_dir = os.getenv("FAISS_EMBEDDINGS_DIR", "/Users/marnaidu/Documents/Learning/assignments-AbhishekM@107270e5032/Final/embeddings_trials")
        self.faiss_store = faiss_store or FaissVectorStore(embeddings_dir)

    # ------------------------------
    # 🔹 Intent Classification
    # ------------------------------
    async def _classify_query_intent(self, query: str) -> str:
        """
        Classify user query intent into one of the supported categories.
        Falls back to "unsupported" if classification fails.
        """
        valid_intents = {
            "chitchat", "meta", "definition-general", "definition-file",
            "trial_search", "results", "adverse", "comparison",
            "reasoning", "summarization", "exploration", "unsupported"
        }

        if not query.strip():
            return "unsupported"

        system_prompt = """Classify this query into one of:
        chitchat, meta, definition-general, definition-file,
        trial_search, results, adverse, comparison,
        reasoning, summarization, exploration, unsupported."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f'Classify this query: "{query}"'}
        ]

        try:
            if not self.llm_service.is_configured():
                return "unsupported"

            intent = (await self.llm_service.check_intent(messages=messages)).strip().lower()
            return intent if intent in valid_intents else "unsupported"

        except Exception as e:
            print(f"Intent classification failed: {e}")
            return "unsupported"

    # ------------------------------
    # 🔹 Query Processing Entry Point
    # ------------------------------
    async def process_query(self, query: str, top_k: int = 5, **kwargs) -> Dict[str, Any]:
        """Main entry point with intent routing and fallback between user data and API."""
        print(f"[RAG] process_query | top_k={top_k} | query='{(query or '')[:100]}'")
        intent = await self._classify_query_intent(query)
        print(f"[RAG] classified_intent='{intent}'")

        results: Dict[str, Any] = {
            "query": query,
            "context": None,
            "relevant_chunks": [],
            "summary": None,
            "insights": None,
            "intent": intent,
            "metadata": {"intent": intent, "data_source": None}
        }

        # Force vector-store retrieval only. If no chunks found, return a deterministic message
        has_user_data = await self._check_user_data_availability()
        print(f"[RAG] has_user_data={has_user_data}")

        if intent == "summarization":
            doc_id = query.split()[-1]
            print(f"[RAG] route=document_overview | doc_id={doc_id}")
            return await self.get_document_overview(doc_id)

        # Always run local RAG over the vector DB (prioritizing FAISS)
        results["metadata"]["data_source"] = "faiss_primary"
        rag = await self._run_rag_pipeline(query, top_k=top_k, **kwargs)

        # If no relevant chunks were found, use a local text-search fallback, then previews
        if not rag.get("relevant_chunks"):
            # Fallback 1: text search across stored documents
            try:
                text_hits = await self.vector_store.search(query, top_k=top_k)
            except Exception:
                text_hits = []

            if text_hits:
                # Normalize to chunk structure used downstream
                ranked = [
                    {
                        "id": itm.get("id", ""),
                        "content": itm.get("content", ""),
                        "metadata": itm.get("metadata", {}),
                        "similarity_score": itm.get("similarity_score", 0.0),
                        "relevance_score": itm.get("similarity_score", 0.0),
                        "doc_id": itm.get("metadata", {}).get("document_id", "unknown"),
                    }
                    for itm in text_hits
                ]
                context = await self._generate_context(ranked)
                response = await self._generate_response(query, ranked, context)
                summary = await self.summary_tool.generate_summary(ranked) if ranked else None
                insights = await self._extract_insights(query, ranked)
                return {
                    **rag,
                    "response": response,
                    "context": context,
                    "relevant_chunks": ranked,
                    "summary": summary,
                    "insights": insights,
                    "metadata": {**rag.get("metadata", {}), "data_source": "vector_db_only_text_fallback"}
                }

            # Fallback 2: show previews from any available chunks
            try:
                any_chunks = await self.vector_store.get_any_chunks(top_k=3)
            except Exception:
                any_chunks = []

            if any_chunks:
                preview = "\n\n".join(c.get("content", "")[:300] for c in any_chunks)
                rag["response"] = (
                    f"Here are some excerpts from your stored documents:\n\n{preview}\n\n"
                    "Ask a more specific question (e.g., include a condition or intervention)."
                )
                rag.setdefault("metadata", {})["data_source"] = "vector_db_only_previews"
                return rag

            # Nothing stored
            rag["response"] = (
                "I couldn't find any stored clinical trial text. Upload a PDF or set the embeddings path."
            )
            rag.setdefault("metadata", {})["data_source"] = "vector_db_only"
            return rag

        rag.setdefault("metadata", {})["data_source"] = "vector_db_only"
        return rag

    # ------------------------------
    # 🔹 Handlers
    # ------------------------------
    async def _handle_general_query(self, query: str, results: Dict[str, Any]) -> Dict[str, Any]:
        """Handle non-RAG intents like chit-chat or definitions."""
        system_prompt = "You are a helpful assistant for chit-chat and general definitions. Answer within 1500 words."
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f'Answer this query: "{query}"'}
        ]
        results["response"] = await self.llm_service.generate_with_context(
            messages=messages, max_tokens=2000, temperature=0.5
        )
        results["metadata"]["data_source"] = "llm_only"
        return results

    async def _handle_with_user_data(
        self, intent: str, query: str, top_k: int, results: Dict[str, Any], **kwargs
    ) -> Dict[str, Any]:
        """Route RAG-related intents to the local pipeline with uploaded user data."""
        rag = await self._run_rag_pipeline(query, top_k=top_k, **kwargs)
        print(f"[RAG] user_data_pipeline | chunks={len(rag.get('relevant_chunks') or [])}")

        if intent == "results":
            rag["focus"] = "trial outcomes"
        elif intent == "adverse":
            rag["focus"] = "safety/adverse events"
        elif intent in {"comparison", "reasoning"}:
            rag["reasoning"] = await self.reasoning_tool.analyze(
                query=query, context=rag.get("context", ""), chunks=rag.get("relevant_chunks", [])
            )
        elif intent == "exploration":
            rag["api_data"] = self.api_fetcher.fetch_clinical_trials(query, max_results=top_k)

        meta = rag.setdefault("metadata", {})
        meta["data_source"] = meta.get("data_source", "user_upload")
        print("[RAG] user_data_final | similarity-based fallback disabled")
        return rag

    async def _handle_with_api_data(
        self, intent: str, query: str, top_k: int, results: Dict[str, Any], **kwargs
    ) -> Dict[str, Any]:
        """Handle intents using only API data (when no uploads available)."""
        if intent not in {"trial_search", "results", "adverse", "comparison", "reasoning", "exploration"}:
            results["response"] = "Try asking about studies, results, or drugs."
            return results

        api_data = self.api_fetcher.fetch_clinical_trials(query, max_results=top_k)
        results["api_data"] = api_data
        results["context"] = self._format_api_data_as_context(api_data)
        trials_count = len(api_data.get("content") or [])
        print(f"[RAG] api_fetch | trials={trials_count}")

        if trials_count == 0:
            results["response"] = (
                "No clinical trials found for your query. Please specify a condition, drug, or other "
                "keyword (e.g., 'breast cancer', 'aspirin')."
            )
        else:
            system_prompt = self._get_system_prompt_for_intent(intent)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f'Query: "{query}"\n\n{results["context"]}'}
            ]
            if self.llm_service.is_configured():
                results["response"] = await self.llm_service.generate_with_context(
                    messages=messages, max_tokens=2000, temperature=0.3
                )
            else:
                # Deterministic fallback summarizing top trials
                top = api_data["content"][: min(3, trials_count)]
                lines = ["Top matching trials:"] + [
                    f"- {t.get('title','N/A')} (Status: {t.get('status','N/A')}, Phase: {t.get('phase','N/A')})"
                    for t in top
                ]
                results["response"] = "\n".join(lines)

        if intent in {"comparison", "reasoning"}:
            results["reasoning"] = await self.reasoning_tool.analyze(query=query, context=results["context"], chunks=[])

        if intent == "results":
            results["focus"] = "trial outcomes"
        elif intent == "adverse":
            results["focus"] = "safety/adverse events"

        return results

    # ------------------------------
    # 🔹 RAG Core Pipeline
    # ------------------------------
    async def _run_rag_pipeline(self, query: str, top_k: int = 5, **kwargs) -> Dict[str, Any]:
        """Embed → Retrieve → Rank → Generate response (+ summary & insights)."""
        query_embedding = await self._embed_query(query)
        print(f"[RAG] embed_ok | dim={len(query_embedding)}")
        retrieved = await self._retrieve_chunks(query_embedding, top_k)
        print(f"[RAG] retrieved={len(retrieved)}")
        ranked = await self._rank_chunks(query, retrieved)
        top_score = ranked[0].get("similarity_score", 0.0) if ranked else 0.0
        print(f"[RAG] ranked={len(ranked)} | top_score={top_score:.3f}")
        context = await self._generate_context(ranked)
        response = await self._generate_response(query, ranked, context)
        summary = await self.summary_tool.generate_summary(ranked) if ranked else None
        insights = await self._extract_insights(query, ranked)

        return {
            "query": query,
            "response": response,
            "context": context,
            "relevant_chunks": ranked,
            "summary": summary,
            "insights": insights,
            "metadata": {
                "chunks_retrieved": len(retrieved),
                "chunks_used": len(ranked),
                "query_embedding_dim": len(query_embedding),
                "data_source": "faiss_primary"
            }
        }

    # ------------------------------
    # 🔹 Helpers
    # ------------------------------
    async def _check_user_data_availability(self) -> bool:
        try:
            return await self.vector_store.get_document_count() > 0
        except Exception:
            return False

    async def _embed_query(self, query: str) -> List[float]:
        try:
            embeddings = await self.embedder.generate_embeddings([{"content": query, "metadata": {"type": "query"}}])
            return embeddings[0]["embedding"]
        except Exception as e:
            print(f"Embedding failed: {e}")
            return []

    async def _retrieve_chunks(self, query_embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
        """Similarity search prioritizing FAISS indexes from embeddings_trials folder."""
        # Check FAISS availability first
        print(f"[RAG] FAISS available: {self.faiss_store.is_available()}")
        print(f"[RAG] FAISS directory: {self.faiss_store.base_dir}")
        
        # First try FAISS indexes (primary source)
        faiss_results = []
        try:
            faiss_results = await self.faiss_store.search_by_vector(query_embedding, top_k=top_k)
            print(f"[RAG] FAISS results: {len(faiss_results)}")
        except Exception as e:
            print(f"[RAG] FAISS search failed: {e}")
            faiss_results = []

        # If FAISS has results, use them as primary source
        if faiss_results:
            print(f"[RAG] Using FAISS as primary source with {len(faiss_results)} results")
            return [
                {
                    "id": meta.get("id", ""),
                    "content": meta.get("content", ""),
                    "metadata": meta,
                    "similarity_score": score,
                    "doc_id": meta.get("document_id", meta.get("doc_id", "unknown"))
                }
                for meta, score in faiss_results
            ]

        # Fallback to ChromaDB if FAISS has no results
        print(f"[RAG] FAISS empty, falling back to ChromaDB")
        try:
            chroma_results = await self.vector_store.similarity_search(query_embedding, top_k=top_k)
            print(f"[RAG] ChromaDB results: {len(chroma_results)}")
        except Exception as e:
            print(f"[RAG] ChromaDB search failed: {e}")
            chroma_results = []

        return [
            {
                "id": meta.get("id", ""),
                "content": meta.get("content", ""),
                "metadata": meta,
                "similarity_score": score,
                "doc_id": meta.get("document_id", meta.get("doc_id", "unknown"))
            }
            for meta, score in chroma_results
        ]

    async def _rank_chunks(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rank retrieved chunks by combined similarity + keyword overlap."""
        # Normalize query by removing very common words to improve keyword overlap
        stop_words = {"what", "is", "are", "the", "a", "an", "in", "on", "of", "to", "for", "about"}
        query_keywords = set(w for w in query.lower().split() if w not in stop_words)

        for chunk in chunks:
            content_keywords = set(chunk["content"].lower().split())
            keyword_overlap = len(query_keywords & content_keywords)
            keyword_score = keyword_overlap / max(len(query_keywords) or 1, 1)
            # If similarity is zero (embedding failure or orthogonal), rely more on keyword overlap
            sim = chunk.get("similarity_score", 0)
            alpha = 0.7 if sim > 0 else 0.2
            chunk["relevance_score"] = (sim * alpha) + (keyword_score * (1 - alpha))

        return sorted(chunks, key=lambda x: x["relevance_score"], reverse=True)

    async def _generate_context(self, chunks: List[Dict[str, Any]]) -> str:
        if not chunks:
            return ""
        parts = []
        for i, c in enumerate(chunks[:3]):
            score = c.get('similarity_score', 0.0)
            parts.append(f"[Context {i+1} | score={score:.3f}] {c['content']}")
        return "\n\n".join(parts)

    async def _generate_response(self, query: str, chunks: List[Dict[str, Any]], context: Optional[str]) -> str:
        if not chunks:
            # Try providing a response from any available chunks to encourage follow-up
            try:
                any_chunks = await self.vector_store.get_any_chunks(top_k=3)
                if any_chunks:
                    preview = "\n\n".join(c.get("content", "")[:300] for c in any_chunks)
                    return f"Here are some excerpts from your uploaded document(s):\n\n{preview}\n\nAsk a more specific question (e.g., include a condition or intervention)."
            except Exception:
                pass
            return "I couldn't find relevant clinical trial information."

        if self.llm_service.is_configured():
            try:
                return await self.llm_service.generate_with_context(query=query, context=context or "")
            except Exception as e:
                print(f"LLM response failed: {e}")

        return f"Based on retrieved data: {chunks[0]['content']}"

    async def _extract_insights(self, query: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "insights": [
                {
                    "chunk_id": c.get("id", ""),
                    "doc_id": c.get("doc_id", "unknown"),
                    "preview": c["content"][:200]
                }
                for c in chunks
            ],
            "confidence": sum(c.get("relevance_score", 0) for c in chunks) / max(len(chunks), 1),
            "total_chunks": len(chunks)
        }

    # ------------------------------
    # 🔹 Keyword Search & Doc Overview
    # ------------------------------
    async def search_by_keywords(self, keywords: List[str], top_k: int = 10) -> Dict[str, Any]:
        query = " ".join(keywords)
        results = await self.process_query(query, top_k=top_k)
        matches = [
            {**c, "keyword_matches": sum(k.lower() in c["content"].lower() for k in keywords)}
            for c in results["relevant_chunks"]
            if any(k.lower() in c["content"].lower() for k in keywords)
        ]
        return {"keywords": keywords, "matching_chunks": matches, "total_matches": len(matches)}

    async def get_document_overview(self, doc_id: str) -> Dict[str, Any]:
        """Fetch summary and preview chunks for a given document."""
        chunks = await self.search_tool.get_chunks_by_document_id(doc_id)
        if not chunks:
            return {"doc_id": doc_id, "error": "Not found"}

        summary = await self.summary_tool.generate_summary(chunks)
        total_content = " ".join(c["content"] for c in chunks)

        return {
            "doc_id": doc_id,
            "summary": summary,
            "total_chunks": len(chunks),
            "total_content_length": len(total_content),
            "preview_chunks": chunks[:5]
        }

    # ------------------------------
    # 🔹 API Formatting
    # ------------------------------
    def _format_api_data_as_context(self, api_data: Dict[str, Any]) -> str:
        if not api_data or not api_data.get("content"):
            return "No API data available."
        return "\n".join(
            f"Trial {i+1}: {trial.get('title', 'N/A')} ({trial.get('status', 'N/A')}, Phase {trial.get('phase', 'N/A')})"
            for i, trial in enumerate(api_data["content"][:5])
        )

    def _get_system_prompt_for_intent(self, intent: str) -> str:
        prompts = {
            "trial_search": "You are a clinical trial search assistant.",
            "results": "You are a clinical trial outcomes specialist.",
            "adverse": "You are a clinical trial safety specialist.",
            "comparison": "You are a clinical trial comparison analyst.",
            "reasoning": "You are a clinical research analyst.",
            "exploration": "You are a clinical trial discovery assistant."
        }
        return prompts.get(intent, "You are a clinical trial assistant.")
