from dataclasses import dataclass
from app.backend.core.distance_function import Vector


@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: Vector
