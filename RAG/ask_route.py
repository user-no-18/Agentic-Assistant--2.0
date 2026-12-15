from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from RAG.generate import ask

router = APIRouter(prefix="/api", tags=["RAG"])


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)


@router.post("/ask")
async def ask_question(request: AskRequest) -> dict:
    try:
        answer = ask(request.query)
        return {
            "query": request.query,
            "answer": answer,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {exc}") from exc
