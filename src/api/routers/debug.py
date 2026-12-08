from fastapi import APIRouter,Depends,HTTPException,status
from langchain_core.documents import Document

from app.clients import logger
from app.rag_workflow_with_guardrails import graph as guardrailed_graph
from app.rag_workflow_new import graph as plain_graph

from api.schemas import (
  ChatRequest,
  DebugRAGStateResponse,
  DebugGuardrailedRAGStateResponse,
  SerializedDocument,
)
from api.security import require_admin_key

router=APIRouter(
  prefix="/internal/debug",
  tags=["debug"],
  dependencies=[Depends(require_admin_key)])


def _serialize_docs(docs:list[Document] | None) -> list[SerializedDocument]:
  return [
    SerializedDocument(
      page_content=doc.page_content,
      metadata=doc.metadata,
    )
    for doc in (docs or [])
  ]

def _common_state(state:dict)->dict:
  prompt=state.get("prompt")
  return {
    "query": state.get("query"),
    "retrieved_docs": _serialize_docs(state.get("retrieved_docs")),
    "context": state.get("context"),
    "prompt": str(prompt) if prompt is not None else None,
    "response": state.get("response"),
  }

@router.post("/rag",response_model=DebugRAGStateResponse)
def debug_rag(request:ChatRequest)->DebugRAGStateResponse:
  try:
    print(request.query)
    state= plain_graph.invoke({"query":request.query})
  except Exception as e:
    print(e)
    logger.error(f"[debug] rag graph invocation failed:{e}")
    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,detail="Failed to process the RAG graph") from e
  return DebugRAGStateResponse(**_common_state(state))


@router.post("/rag_with_guardrails", response_model=DebugGuardrailedRAGStateResponse)
async def debug_rag_with_guardrails(
    request: ChatRequest,
) -> DebugGuardrailedRAGStateResponse:
    # Runs the guardrailed graph (the one the /chat endpoint serves) and returns
    # its complete final state, including the guardrail status/stage/message.
    try:
        state = await guardrailed_graph.ainvoke({"query": request.query})
    except Exception as e:
        logger.error(f"[debug] guardrailed graph invocation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to run the guardrailed RAG graph.",
        ) from e
    return DebugGuardrailedRAGStateResponse(
        **_common_state(state),
        guardrail_status=state.get("guardrail_status"),
        guardrail_stage=state.get("guardrail_stage"),
        guardrail_message=state.get("guardrail_message"),
    )