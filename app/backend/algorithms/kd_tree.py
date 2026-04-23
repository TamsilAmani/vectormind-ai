from dataclasses import dataclass
from typing import Optional
import heapq
from app.backend.data_types.vector_item import VectorItem
from app.backend.core.distance_function import DistFn, Vector
from typing import List, Tuple


@dataclass
class KDNode:
    item: VectorItem
    left: Optional["KDNode"] = None
    right: Optional["KDNode"] = None


class KDTree:
    """
    KD-tree nearest-neighbour index.

    This file implements the exact KNN search over a binary space
    partitioning tree, plus its node type. It works well in low
    dimensions and prunes subtrees that cannot hold a closer point.
    """

    def __init__(self, dims: int):
        self.dims = dims
        self.root: Optional[KDNode] = None

    def insert(self, item: VectorItem) -> None:
        self.root = self._insert(self.root, item, depth=0)

    def _insert(self, node: Optional[KDNode], item: VectorItem, depth: int) -> KDNode:
        if node is None:
            return KDNode(item)
        axis = depth % self.dims
        if item.emb[axis] < node.item.emb[axis]:
            node.left = self._insert(node.left, item, depth + 1)
        else:
            node.right = self._insert(node.right, item, depth + 1)
        return node

    def knn(self, query: Vector, k: int, dist_fn: DistFn) -> List[Tuple[float, int]]:
        heap = []
        self._knn(self.root, query, k, depth=0, dist_fn=dist_fn, heap=heap)
        results = [(-d, id) for d, id in heap]
        results.sort()
        return results

    def _knn(
        self, node: Optional[KDNode], query: Vector, k: int, depth: int, dist_fn: DistFn, heap: list
    ) -> None:
        if node is None:
            return

        dn = dist_fn(query, node.item.emb)

        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, node.item.id))
            if len(heap) > k:
                heapq.heappop(heap)

        axis = depth % self.dims
        diff = query[axis] - node.item.emb[axis]

        closer = node.left if diff < 0 else node.right
        farther = node.right if diff < 0 else node.left

        self._knn(closer, query, k, depth + 1, dist_fn, heap)

        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, query, k, depth + 1, dist_fn, heap)

    def rebuild(self, items: List[VectorItem]) -> None:
        self.root = None
        for item in items:
            self.insert(item)
