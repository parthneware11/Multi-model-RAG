from fastapi import FastAPI, UploadFile, File, Form
from vision import analyze_image
from embeddings import get_text_embedding, get_image_embedding, combine_embeddings
from retriever import VectorStore
from reranker import rerank
from context_builder import build_context
from llm import generate_response
import json

app = FastAPI()
vector_store = VectorStore(dim=384)

@app.post("/search")
async def search(file: UploadFile = File(...), query: str = Form(...)):
    image_bytes = await file.read()

    vision_data = analyze_image(image_bytes)

    text_emb = get_text_embedding(query)
    image_emb = get_image_embedding(image_bytes)
    combined_emb = combine_embeddings(text_emb, image_emb)

    results = vector_store.search(combined_emb)

    reranked = rerank(results, query)

    context = build_context(reranked, query)

    answer = generate_response(context)

    return {
        "answer": answer,
        "recommendations": reranked[:3]
    }