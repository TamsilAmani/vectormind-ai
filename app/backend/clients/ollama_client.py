import requests
import json
from typing import List, Optional


class OllamaClient:
    """
    Ollama REST API client.

    This file wraps the local Ollama HTTP API, exposing methods to
    check availability, produce text embeddings, and generate LLM
    responses. It fails gracefully so the rest of the system keeps
    running when Ollama is offline.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 11434):
        self.base_url = f"http://{host}:{port}"
        self.embed_model = "nomic-embed-text"
        self.gen_model = "llama3.2"

    def is_available(self) -> bool:
        try:
            res = requests.get(
                f"{self.base_url}/api/tags", timeout=2
            )
            return res.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def embed(self, text: str) -> List[float]:
        try:
            res = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.embed_model, "prompt": text},
                timeout=(3, 30),
            )
            if res.status_code != 200:
                return []
            return res.json().get("embedding", [])

        except requests.exceptions.RequestException:
            return []

    def generate(self, prompt: str) -> str:
        try:
            res = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.gen_model, "prompt": prompt, "stream": False},
                timeout=(3, 180),
            )
            if res.status_code != 200:
                return "ERROR: Ollama unavailable. Run: ollama serve"
            return res.json().get("response", "")

        except requests.exceptions.RequestException:
            return "ERROR: Ollama unavailable. Run: ollama serve"
