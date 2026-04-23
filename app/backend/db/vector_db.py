import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.backend.core.distance_function import Vector, DistFn, get_dist_fn
from app.backend.data_types.vector_item import VectorItem
from app.backend.algorithms.brute_force import BruteForce
from app.backend.algorithms.kd_tree import KDTree
from app.backend.algorithms.hnsw import HNSW


@dataclass
class Hit:
    id: int
    metadata: str
    category: str
    emb: Vector
    distance: float


@dataclass
class SearchResult:
    hits: List[Hit]
    latency_us: int
    algo: str
    metric: str


@dataclass
class BenchmarkResult:
    bruteforce_us: int
    kdtree_us: int
    hnsw_us: int
    item_count: int


class VectorDB:
    """
    Demo vector database (16D index).

    This file is the facade over the BruteForce, KDTree, and HNSW
    indexes. It manages ids, fans writes out to all indexes, routes
    each search to one algorithm, hydrates results, and defines the
    result/benchmark record types returned to callers.
    """

    def __init__(self, dims: int):
        self.dims = dims
        self.store: Dict[int, VectorItem] = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(M=16, ef_build=200)
        self._lock = threading.Lock()
        self._next_id = 1

    def insert(self, metadata: str, category: str, emb: Vector, dist_fn: DistFn) -> int:
        with self._lock:
            item = VectorItem(id=self._next_id, metadata=metadata, category=category, emb=emb)
            self._next_id += 1

            self.store[item.id] = item
            self.bf.insert(item)
            self.kdt.insert(item)
            self.hnsw.insert(item, dist_fn)

            return item.id

    def remove(self, item_id: int) -> bool:
        with self._lock:
            if item_id not in self.store:
                return False

            del self.store[item_id]
            self.bf.remove(item_id)
            self.hnsw.remove(item_id)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def search(self, query: Vector, k: int, metric: str, algo: str) -> SearchResult:
        with self._lock:
            dist_fn = get_dist_fn(metric)

            t0 = time.perf_counter()

            if algo == "bruteforce":
                raw = self.bf.knn(query, k, dist_fn)
            elif algo == "kdtree":
                raw = self.kdt.knn(query, k, dist_fn)
            else:
                raw = self.hnsw.knn(query, k, ef=50, dist_fn=dist_fn)

            latency_us = int((time.perf_counter() - t0) * 1_000_000)

            hits = []
            for dist, item_id in raw:
                if item_id in self.store:
                    item = self.store[item_id]
                    hits.append(
                        Hit(
                            id=item.id,
                            metadata=item.metadata,
                            category=item.category,
                            emb=item.emb,
                            distance=dist,
                        )
                    )

            return SearchResult(hits=hits, latency_us=latency_us, algo=algo, metric=metric)

    def benchmark(self, query: Vector, k: int, metric: str) -> BenchmarkResult:
        with self._lock:
            dist_fn = get_dist_fn(metric)

            def time_fn(fn) -> int:
                t0 = time.perf_counter()
                fn()
                return int((time.perf_counter() - t0) * 1_000_000)

            return BenchmarkResult(
                bruteforce_us=time_fn(lambda: self.bf.knn(query, k, dist_fn)),
                kdtree_us=time_fn(lambda: self.kdt.knn(query, k, dist_fn)),
                hnsw_us=time_fn(lambda: self.hnsw.knn(query, k, ef=50, dist_fn=dist_fn)),
                item_count=len(self.store),
            )

    def all_items(self) -> List[VectorItem]:
        with self._lock:
            return list(self.store.values())

    def size(self) -> int:
        with self._lock:
            return len(self.store)

    def hnsw_info(self):
        with self._lock:
            G = self.hnsw.G
            top_layer = self.hnsw.top_layer
            max_l = max(top_layer + 1, 1)

            nodes_per_layer = [0] * max_l
            edges_per_layer = [0] * max_l
            nodes = []
            edges = []

            for node_id, node in G.items():
                nodes.append({
                    "id": node_id,
                    "metadata": node.item.metadata,
                    "category": node.item.category,
                    "max_layer": node.max_layer
                })
                for lc in range(min(node.max_layer + 1, max_l)):
                    nodes_per_layer[lc] += 1
                    if lc < len(node.nbrs):
                        for nid in node.nbrs[lc]:
                            if node_id < nid:
                                edges_per_layer[lc] += 1
                                edges.append({
                                    "src": node_id,
                                    "dst": nid,
                                    "layer": lc
                                })

            return {
                "top_layer": top_layer,
                "node_count": len(G),
                "nodes_per_layer": nodes_per_layer,
                "edges_per_layer": edges_per_layer,
                "nodes": nodes,
                "edges": edges
            }
