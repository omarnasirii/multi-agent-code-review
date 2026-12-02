"""
Hybrid RAG retrieval: BM25 (keyword) + dense embeddings (semantic).
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path
import json

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


@dataclass
class RetrievalResult:
    content: str
    file_path: str
    score: float
    source: str  # "bm25" or "dense" or "hybrid"


class HybridRetriever:
    def __init__(
        self,
        collection: str = "codebase",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        bm25_weight: float = 0.4,
        dense_weight: float = 0.6,
        qdrant_url: str = "http://localhost:6333"
    ):
        self.collection = collection
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        
        # Dense embeddings
        self.encoder = SentenceTransformer(embedding_model)
        self.qdrant = QdrantClient(url=qdrant_url)
        
        # BM25 index (built on-demand)
        self.bm25_index = None
        self.bm25_corpus = []
        self.bm25_metadata = []
    
    def index_codebase(self, repo_path: str, file_extensions: List[str] = None):
        """Index entire codebase for retrieval."""
        file_extensions = file_extensions or [".py", ".js", ".ts", ".java", ".go", ".rs", ".cpp", ".h"]
        
        # Clear existing collection
        self._ensure_collection()
        
        points = []
        bm25_docs = []
        bm25_meta = []
        point_id = 0
        
        for ext in file_extensions:
            for file_path in Path(repo_path).rglob(f"*{ext}"):
                if ".git" in str(file_path) or "__pycache__" in str(file_path):
                    continue
                
                try:
                    content = file_path.read_text(encoding="utf-8", errors="ignore")
                    if not content.strip():
                        continue
                    
                    # Chunk by functions/classes (simple heuristic)
                    chunks = self._chunk_code(content, str(file_path))
                    
                    for chunk in chunks:
                        # Dense vector
                        vector = self.encoder.encode(chunk["text"]).tolist()
                        
                        points.append(PointStruct(
                            id=point_id,
                            vector=vector,
                            payload={
                                "file_path": chunk["file_path"],
                                "content": chunk["text"],
                                "symbol": chunk.get("symbol", ""),
                                "line_start": chunk.get("line_start", 0),
                                "line_end": chunk.get("line_end", 0)
                            }
                        ))
                        
                        # BM25 corpus
                        bm25_docs.append(chunk["text"].split())
                        bm25_meta.append({
                            "file_path": chunk["file_path"],
                            "content": chunk["text"],
                            "symbol": chunk.get("symbol", ""),
                            "line_start": chunk.get("line_start", 0),
                            "line_end": chunk.get("line_end", 0)
                        })
                        point_id += 1
                
                except Exception as e:
                    print(f"Failed to index {file_path}: {e}")
        
        # Upsert to Qdrant
        if points:
            self.qdrant.upsert(collection_name=self.collection, points=points)
        
        # Build BM25 index
        if bm25_docs:
            self.bm25_index = BM25Okapi(bm25_docs)
            self.bm25_corpus = bm25_docs
            self.bm25_metadata = bm25_meta
        
        print(f"Indexed {point_id} chunks from {repo_path}")
    
    def _ensure_collection(self):
        collections = self.qdrant.get_collections().collections
        if self.collection not in [c.name for c in collections]:
            self.qdrant.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE)  # bge-small = 384 dim
            )
    
    def _chunk_code(self, content: str, file_path: str) -> List[Dict]:
        """Simple chunking by functions/classes."""
        import re
        chunks = []
        lines = content.split("\n")
        
        # Find function/class definitions
        pattern = re.compile(r"^\s*(def|class|async def|function|const|let|var)\s+(\w+)")
        
        current_chunk = {"text": "", "file_path": file_path, "symbol": "", "line_start": 0, "line_end": 0}
        
        for i, line in enumerate(lines):
            match = pattern.match(line)
            if match and current_chunk["text"]:
                # Save previous chunk
                current_chunk["line_end"] = i
                chunks.append(current_chunk.copy())
                # Start new chunk
                current_chunk = {"text": line + "\n", "file_path": file_path, "symbol": match.group(2), "line_start": i, "line_end": i}
            else:
                current_chunk["text"] += line + "\n"
        
        # Don't forget last chunk
        if current_chunk["text"]:
            current_chunk["line_end"] = len(lines)
            chunks.append(current_chunk)
        
        # If no functions found, chunk by fixed size
        if not chunks:
            chunk_size = 50
            for i in range(0, len(lines), chunk_size):
                chunk_text = "\n".join(lines[i:i+chunk_size])
                chunks.append({
                    "text": chunk_text,
                    "file_path": file_path,
                    "symbol": "",
                    "line_start": i,
                    "line_end": min(i+chunk_size, len(lines))
                })
        
        return chunks
    
    def retrieve(self, query: str, files: List[str] = None, top_k: int = 10) -> Dict[str, Any]:
        """Hybrid retrieval: BM25 + dense + rerank."""
        results = {}
        
        # Dense retrieval
        dense_results = self._dense_retrieve(query, files, top_k * 2)
        results["dense"] = dense_results
        
        # BM25 retrieval
        bm25_results = self._bm25_retrieve(query, files, top_k * 2)
        results["bm25"] = bm25_results
        
        # Hybrid merge and rerank
        hybrid = self._merge_and_rerank(dense_results, bm25_results, query, top_k)
        results["hybrid"] = hybrid
        
        # Also extract conventions and bug patterns
        results["conventions"] = self._get_conventions(files)
        results["bug_patterns"] = self._get_bug_patterns(files)
        
        return results
    
    def _dense_retrieve(self, query: str, files: List[str], top_k: int) -> List[RetrievalResult]:
        query_vector = self.encoder.encode(query).tolist()
        
        filter_condition = None
        if files:
            filter_condition = {"must": [{"key": "file_path", "match": {"any": files}}]}
        
        hits = self.qdrant.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=top_k,
            query_filter=filter_condition
        )
        
        return [
            RetrievalResult(
                content=hit.payload["content"],
                file_path=hit.payload["file_path"],
                score=hit.score,
                source="dense"
            )
            for hit in hits
        ]
    
    def _bm25_retrieve(self, query: str, files: List[str], top_k: int) -> List[RetrievalResult]:
        if not self.bm25_index:
            return []
        
        tokenized_query = query.split()
        scores = self.bm25_index.get_scores(tokenized_query)
        
        # Filter by files if specified
        if files:
            file_set = set(files)
            filtered = [(i, s) for i, s in enumerate(scores) 
                       if self.bm25_metadata[i]["file_path"] in file_set]
        else:
            filtered = [(i, s) for i, s in enumerate(scores)]
        
        filtered.sort(key=lambda x: x[1], reverse=True)
        
        return [
            RetrievalResult(
                content=self.bm25_metadata[i]["content"],
                file_path=self.bm25_metadata[i]["file_path"],
                score=s,
                source="bm25"
            )
            for i, s in filtered[:top_k]
        ]
    
    def _merge_and_rerank(self, dense: List[RetrievalResult], bm25: List[RetrievalResult], 
                          query: str, top_k: int) -> List[RetrievalResult]:
        """Merge results with weighted scores, deduplicate by content similarity."""
        combined = {}
        
        for r in dense:
            key = r.file_path + ":" + r.content[:100]
            combined[key] = combined.get(key, {"bm25": 0, "dense": 0, "result": r})
            combined[key]["dense"] = r.score
            combined[key]["result"] = r
        
        for r in bm25:
            key = r.file_path + ":" + r.content[:100]
            combined[key] = combined.get(key, {"bm25": 0, "dense": 0, "result": r})
            combined[key]["bm25"] = r.score
            combined[key]["result"] = r
        
        # Normalize scores and compute hybrid
        for key, data in combined.items():
            dense_norm = data["dense"]  # cosine similarity 0-1
            bm25_norm = min(data["bm25"] / 20.0, 1.0)  # BM25 scores vary, normalize
            data["hybrid_score"] = self.dense_weight * dense_norm + self.bm25_weight * bm25_norm
        
        # Sort and return top_k
        sorted_results = sorted(combined.values(), key=lambda x: x["hybrid_score"], reverse=True)
        return [data["result"] for data in sorted_results[:top_k]]
    
    def _get_conventions(self, files: List[str]) -> str:
        """Retrieve project convention files."""
        conventions = []
        for f in files:
            if any(c in f.lower() for c in ["convention", "style", "lint", "contributing", "readme"]):
                content = self._get_file_content(f)
                if content:
                    conventions.append(f"### {f}\n{content[:2000]}")
        return "\n\n".join(conventions) if conventions else "No convention files found."
    
    def _get_bug_patterns(self, files: List[str]) -> str:
        """Retrieve known bug patterns from codebase."""
        patterns = []
        for f in files:
            if any(p in f.lower() for p in ["bug", "fix", "issue", "hotfix"]):
                content = self._get_file_content(f)
                if content:
                    patterns.append(f"### {f}\n{content[:1500]}")
        return "\n\n".join(patterns) if patterns else "No bug pattern files found."
    
    def _get_file_content(self, file_path: str) -> str:
        """Get file content from Qdrant."""
        hits = self.qdrant.scroll(
            collection_name=self.collection,
            scroll_filter={"must": [{"key": "file_path", "match": {"value": file_path}}]},
            limit=1
        )
        if hits[0]:
            return hits[0][0].payload.get("content", "")
        return ""