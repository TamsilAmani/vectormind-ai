from typing import List

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.backend.core.distance_function import get_dist_fn
from app.backend.schemas.api_requests import AskRequest, DocInsertRequest, InsertRequest
from app.backend.core.utils import parse_vector
from app.backend.db.vector_db import VectorDB
from app.backend.db.document_db import DocumentDB
from app.backend.clients.ollama_client import OllamaClient
from app.backend.seed.demo_data import load_demo

from fastapi import Query
from fastapi.responses import JSONResponse

DIMS = 16

app = FastAPI(title="VectorDB Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

db = VectorDB(dims=DIMS)
doc_db = DocumentDB()
ollama = OllamaClient(host="127.0.0.1", port=11434)


@app.on_event("startup")
def startup():
    load_demo(db)

    ollama_up = ollama.is_available()
    print("=== VectorDB Engine ===")
    print("http://localhost:8080")
    print(f"{db.size()} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print(f"Ollama: {'ONLINE' if ollama_up else 'OFFLINE (install from ollama.com)'}")
    if ollama_up:
        print(f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}")


@app.get("/search")
def search(
    v: str = Query(..., description="Comma-separated floats"),
    k: int = Query(5),
    metric: str = Query("cosine"),
    algo: str = Query("hnsw"),
):
    query = parse_vector(v)
    if len(query) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"}, status_code=400)

    result = db.search(query, k, metric, algo)

    return {
        "results": [
            {
                "id": hit.id,
                "metadata": hit.metadata,
                "category": hit.category,
                "distance": round(hit.distance, 6),
                "embedding": hit.emb,
            }
            for hit in result.hits
        ],
        "latencyUs": result.latency_us,
        "algo": result.algo,
        "metric": result.metric,
    }


@app.post("/insert")
def insert(body: InsertRequest):
    if len(body.embedding) != DIMS:
        return JSONResponse({"error": "invalid body"}, status_code=400)

    item_id = db.insert(
        metadata=body.metadata,
        category=body.category,
        emb=body.embedding,
        dist_fn=get_dist_fn("cosine"),
    )
    return {"id": item_id}


@app.delete("/delete/{item_id}")
def delete_item(item_id: int):
    ok = db.remove(item_id)
    return {"ok": ok}


@app.get("/items")
def list_items():
    items = db.all_items()
    return [
        {"id": v.id, "metadata": v.metadata, "category": v.category, "embedding": v.emb}
        for v in items
    ]


@app.get("/benchmark")
def benchmark(v: str = Query(...), k: int = Query(5), metric: str = Query("cosine")):
    query = parse_vector(v)
    if len(query) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"}, status_code=400)

    result = db.benchmark(query, k, metric)
    return {
        "bruteforceUs": result.bruteforce_us,
        "kdtreeUs": result.kdtree_us,
        "hnswUs": result.hnsw_us,
        "itemCount": result.item_count,
    }


@app.get("/status")
def status():
    available = ollama.is_available()
    return {
        "ollamaAvailable": available,
        "embedModel": ollama.embed_model,
        "genModel": ollama.gen_model,
        "docDims": doc_db.dims,
        "docCount": doc_db.size(),
    }


@app.get("/stats")
def stats():
    return {
        "demoVectors": db.size(),
        "docChunks": doc_db.size(),
        "dims": DIMS,
        "docDims": doc_db.dims,
    }


def chunk_text(text: str, chunk_words: int = 250, overlap_words: int = 30) -> List[str]:
    words = text.split()

    if not words:
        return []

    if len(words) <= chunk_words:
        return [text]

    chunks = []
    step = chunk_words - overlap_words

    i = 0
    while i < len(words):
        end = min(i + chunk_words, len(words))
        chunk = " ".join(words[i:end])
        chunks.append(chunk)
        if end == len(words):
            break
        i += step

    return chunks


@app.post("/doc/insert")
def doc_insert(body: DocInsertRequest):
    if not body.title or not body.text:
        return JSONResponse({"error": "need title and text"}, status_code=400)

    chunks = chunk_text(body.text, chunk_words=250, overlap_words=30)
    ids = []

    for i, chunk in enumerate(chunks):
        emb = ollama.embed(chunk)
        if not emb:
            return JSONResponse(
                {
                    "error": "Ollama unavailable. Install from https://ollama.com "
                    "then run: ollama pull nomic-embed-text && ollama pull llama3.2"
                },
                status_code=503,
            )

        chunk_title = f"{body.title} [{i+1}/{len(chunks)}]" if len(chunks) > 1 else body.title
        ids.append(doc_db.insert(chunk_title, chunk, emb))

    return {"ids": ids, "chunks": len(chunks), "dims": doc_db.dims}


@app.post("/doc/ask")
def doc_ask(body: AskRequest):
    if not body.question:
        return JSONResponse({"error": "need question"}, status_code=400)

    q_emb = ollama.embed(body.question)
    if not q_emb:
        return JSONResponse({"error": "Ollama unavailable"}, status_code=503)

    hits = doc_db.search(q_emb, body.k)
    if not hits:
        return {
            "answer": "No relevant documents found. " "Please insert some documents first.",
            "contexts": [],
        }

    context = ""
    for dist, doc in hits:
        context += f"---\n{doc.title}\n{doc.text}\n"

    prompt = (
        "You are a helpful assistant. Answer the question using ONLY "
        "the context below. If the answer is not in the context, say "
        '"I don\'t know based on the provided documents."\n\n'
        f"Context:\n{context}"
        f"\nQuestion: {body.question}\nAnswer:"
    )

    answer = ollama.generate(prompt)

    return {
        "answer": answer,
        "contexts": [
            {"id": doc.id, "title": doc.title, "distance": round(dist, 4)} for dist, doc in hits
        ],
    }


@app.delete("/doc/delete/{item_id}")
def doc_delete(item_id: int):
    ok = doc_db.remove(item_id)
    return {"ok": ok}


@app.get("/doc/list")
def doc_list():
    docs = doc_db.all_items()
    return [
        {
            "id": d.id,
            "title": d.title,
            "preview": d.text[:120] + ("…" if len(d.text) > 120 else ""),
            "words": len(d.text.split()),
        }
        for d in docs
    ]


@app.get("/hnsw-info")
def hnsw_info():
    info = db.hnsw_info()

    return {
        "topLayer": info["top_layer"],
        "nodeCount": info["node_count"],
        "nodesPerLayer": info["nodes_per_layer"],
        "edgesPerLayer": info["edges_per_layer"],
        "nodes": [
            {
                "id": n["id"],
                "metadata": n["metadata"],
                "category": n["category"],
                "maxLyr": n["max_layer"],
            }
            for n in info["nodes"]
        ],
        "edges": [
            {
                "src": e["src"],
                "dst": e["dst"],
                "lyr": e["layer"],
            }
            for e in info["edges"]
        ],
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=False)
