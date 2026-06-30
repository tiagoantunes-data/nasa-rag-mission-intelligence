import chromadb
from chromadb.config import Settings
from typing import Dict, List, Optional
from pathlib import Path

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")
    
    # Look for ChromaDB directories
    chroma_dirs = [d for d in current_dir.iterdir() if d.is_dir() and 'chroma' in d.name.lower()]

    for chroma_dir in chroma_dirs:
        try:
            client = chromadb.PersistentClient(
                path=str(chroma_dir),
                settings=Settings(anonymized_telemetry=False)
            )
            collections = client.list_collections()

            for col in collections:
                key = f"{chroma_dir.name}/{col.name}"
                try:
                    count = col.count()
                except Exception:
                    count = 0
                backends[key] = {
                    'directory': str(chroma_dir),
                    'collection_name': col.name,
                    'display_name': f"{chroma_dir.name} → {col.name} ({count} docs)",
                    'count': str(count),
                }

        except Exception as e:
            key = chroma_dir.name
            backends[key] = {
                'directory': str(chroma_dir),
                'collection_name': '',
                'display_name': f"{chroma_dir.name} (error: {str(e)[:40]})",
                'count': '0',
            }

    return backends

def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""

    try:
        client = chromadb.PersistentClient(
            path=chroma_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        collection = client.get_collection(name=collection_name)
        return collection, True, None
    except Exception as e:
        return None, False, str(e)

def retrieve_documents(collection, query: str, n_results: int = 3, 
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    where_filter = None

    if mission_filter and mission_filter.lower() not in ("all", "none", ""):
        where_filter = {"mission": {"$eq": mission_filter}}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter
    )
    return results

def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""
    
    context_parts = ["=== RETRIEVED CONTEXT ==="]

    for i, (doc, meta) in enumerate(zip(documents, metadatas)):
        mission = meta.get('mission', 'unknown').replace('_', ' ').title()
        source = meta.get('source', 'unknown')
        category = meta.get('document_category', 'unknown').replace('_', ' ').title()

        header = f"\n[Source {i+1}] Mission: {mission} | File: {source} | Category: {category}"
        context_parts.append(header)

        max_len = 800
        content = doc[:max_len] + "..." if len(doc) > max_len else doc
        context_parts.append(content)

    return "\n".join(context_parts)