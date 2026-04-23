import math
import random
import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.backend.data_types.vector_item import VectorItem
from app.backend.core.distance_function import DistFn, Vector


@dataclass
class HNSWNode:
    item: VectorItem
    max_layer: int
    nbrs: List[List[int]] = field(default_factory=list)

    def __post_init__(self):
        self.nbrs = [[] for _ in range(self.max_layer + 1)]


class HNSW:
    """
    HNSW (Hierarchical Navigable Small World) index.

    This file implements the approximate nearest-neighbour graph index
    and its per-node type. It builds a layered graph and navigates it
    to answer KNN queries quickly on high-dimensional vectors.
    """

    def __init__(self, M: int = 16, ef_build: int = 200):
        self.M = M
        self.M0 = 2 * M
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(M)
        self.G: Dict[int, HNSWNode] = {}
        self.top_layer = -1
        self.entry_pt = -1
        self._rng = random.Random(42)

    def _rand_level(self) -> int:
        return int(math.floor(-math.log(self._rng.random()) * self.mL))


    def _search_layer(
        self, query: Vector, entry_point: int, ef: int, layer: int, dist_fn: DistFn
    ) -> List[Tuple[float, int]]:

        visited = {entry_point}
        d0 = dist_fn(query, self.G[entry_point].item.emb)

        cands = [(d0, entry_point)]

        found = [(-d0, entry_point)]

        while cands:
            cd, cid = heapq.heappop(cands)

            worst_found = -found[0][0]
            if len(found) >= ef and cd > worst_found:
                break

            node = self.G.get(cid)
            if node is None or layer >= len(node.nbrs):
                continue

            for nid in node.nbrs[layer]:
                if nid in visited or nid not in self.G:
                    continue
                visited.add(nid)

                nd = dist_fn(query, self.G[nid].item.emb)
                worst_found = -found[0][0]

                if len(found) < ef or nd < worst_found:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        results = [(-d, nid) for d, nid in found]
        results.sort()
        return results


    def insert(self, item: VectorItem, dist_fn: DistFn) -> None:
        node_id = item.id
        level = self._rand_level()
        self.G[node_id] = HNSWNode(item=item, max_layer=level)

        if self.entry_pt == -1:
            self.entry_pt = node_id
            self.top_layer = level
            return

        ep = self.entry_pt

        for lc in range(self.top_layer, level, -1):
            W = self._search_layer(item.emb, ep, ef=1, layer=lc, dist_fn=dist_fn)
            if W:
                ep = W[0][1]

        for lc in range(min(self.top_layer, level), -1, -1):
            W = self._search_layer(item.emb, ep, self.ef_build, lc, dist_fn)
            max_m = self.M0 if lc == 0 else self.M
            selected = [nid for _, nid in W[:max_m]]

            self.G[node_id].nbrs[lc] = selected

            for nid in selected:
                if nid not in self.G:
                    continue
                neighbours = self.G[nid].nbrs[lc]
                neighbours.append(node_id)

                if len(neighbours) > max_m:
                    pruned = sorted(
                        [(dist_fn(self.G[nid].item.emb, self.G[c].item.emb), c)
                        for c in neighbours if c in self.G]
                    )
                    self.G[nid].nbrs[lc] = [c for _, c in pruned[:max_m]]

            if W:
                ep = W[0][1]

        if level > self.top_layer:
            self.top_layer = level
            self.entry_pt = node_id


    def knn(self, query: Vector, k: int, ef: int, dist_fn: DistFn) -> List[Tuple[float, int]]:
        if self.entry_pt == -1:
            return []

        ep = self.entry_pt

        for lc in range(self.top_layer, 0, -1):
            W = self._search_layer(query, ep, ef=1, layer=lc, dist_fn=dist_fn)
            if W:
                ep = W[0][1]

        W = self._search_layer(query, ep, max(ef, k), layer=0, dist_fn=dist_fn)
        return W[:k]
