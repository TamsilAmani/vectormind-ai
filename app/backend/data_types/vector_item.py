from dataclasses import dataclass, field
from typing import List


@dataclass
class VectorItem:
    id: int
    metadata: str
    category: str
    emb: List[float]
