import json
from typing import List


def json_string(s: str) -> str:
    return json.dumps(s)


def json_vector(v: List[float]) -> str:
    return "[" + ",".join(f"{x:.4f}" for x in v) + "]"


def parse_vector(s: str) -> List[float]:
    try:
        return [float(x) for x in s.split(",") if x.strip()]
    except ValueError:
        return []
