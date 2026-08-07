from fastapi import FastAPI
from rag import RAGPipeline
from pydantic import BaseModel

app = FastAPI()
rag_pipeline = None

@app.on_event("startup")
async def startup_event():
    global rag_pipeline
    rag_pipeline = RAGPipeline()

class AskRequest(BaseModel):
    question: str
    top_k: int = 3

@app.get("/health")
async def health_check():
    return {"status": "ok", "pipeline_ready": rag_pipeline is not None}

@app.post("/ask")
async def ask(request: AskRequest):
    response = rag_pipeline.ask(request.question, top_k=request.top_k)
    return {"answer": response}