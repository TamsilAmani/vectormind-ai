from dataclasses import dataclass, field
from typing import List, Tuple
from app.backend.data_types.vector_item import VectorItem
from app.backend.core.distance_function import DistFn, Vector


class BruteForce:
    """
    Brute-force nearest-neighbour search index.

    This file implements the exact O(N*d) KNN search that scans every
    stored vector on each query. It is the correctness baseline for the
    system and the fallback index used on small datasets.
    """

    def __init__(self):
        self.items: List[VectorItem] = []

    def insert(self, item: VectorItem) -> None:
        self.items.append(item)

    def knn(self, query: Vector, k: int, dist_fn: DistFn) -> List[Tuple[float, int]]:
        distances = [(dist_fn(query, item.emb), item.id) for item in self.items]
        distances.sort(key=lambda x: x[0])
        return distances[:k]

    def remove(self, item_id: int) -> None:
        self.items = [v for v in self.items if v.id != item_id]
