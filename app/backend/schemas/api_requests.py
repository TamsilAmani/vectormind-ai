from typing import List
from pydantic import BaseModel


class InsertRequest(BaseModel):
    metadata: str
    category: str
    embedding: List[float]


class DocInsertRequest(BaseModel):
    title: str
    text: str


class AskRequest(BaseModel):
    question: str
    k: int = 3
