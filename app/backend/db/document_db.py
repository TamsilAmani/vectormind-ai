import threading
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from app.backend.core.distance_function import Vector, DistFn, cosine
from app.backend.data_types.vector_item import VectorItem
from app.backend.algorithms.brute_force import BruteForce
from app.backend.algorithms.hnsw import HNSW

from app.backend.data_types.doc_item import DocItem


class DocumentDB:
    """
    Document database for real text embeddings.

    This file stores document chunks with their Ollama embeddings and
    serves cosine-similarity retrieval for RAG. It adaptively uses
    BruteForce for small sets and HNSW otherwise, with a relevance
    threshold to drop irrelevant matches.
    """

    def __init__(self):
        self.store: Dict[int, DocItem] = {}
        self.hnsw = HNSW(M=16, ef_build=200)
        self.bf = BruteForce()
        self._lock = threading.Lock()
        self._next_id = 1
        self.dims = 0

    def insert(self, title: str, text: str, emb: Vector) -> int:
        with self._lock:
            if self.dims == 0:
                self.dims = len(emb)

            item = DocItem(id=self._next_id, title=title, text=text, emb=emb)
            self._next_id += 1

            self.store[item.id] = item

            vi = VectorItem(id=item.id, metadata=title, category="doc", emb=emb)
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)

            return item.id

    def search(self, query: Vector, k: int, max_dist: float = 0.7) -> List[Tuple[float, DocItem]]:
        with self._lock:
            if not self.store:
                return []

            if len(self.store) < 10:
                raw = self.bf.knn(query, k, cosine)
            else:
                raw = self.hnsw.knn(query, k, ef=50, dist_fn=cosine)

            results = []
            for dist, item_id in raw:
                if item_id in self.store and dist <= max_dist:
                    results.append((dist, self.store[item_id]))

            return results

    def remove(self, item_id: int) -> bool:
        with self._lock:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.hnsw.remove(item_id)
            self.bf.remove(item_id)
            return True

    def all_items(self) -> List[DocItem]:
        with self._lock:
            return list(self.store.values())

    def size(self) -> int:
        with self._lock:
            return len(self.store)
