# import re 
# import time
# from collections.abc import Iterator 
# from pathlib import Path

# from fastapi import APIRouter,HTTPException,status
# from fastapi.responses import StreamingResponse
# from langfuse import get_client,propagate_attributes
# from langfuse.langchain import CallbackHandler

# from app.clients import logger 
# from app.rag_workflow_with_guardrails import graph 
# from app.vector_store import app_params,vs 

# from api.schemas import ChatRequest,UploadedFilesResponse

# # The `callbacks` configuration in `graph.invoke()` is used to **track and observe what happens inside your LangGraph execution**, including LLM calls, chains, and other instrumented operations.

# # Let's understand your exact code.

# # ## **1. Your code**

# # ```
# # result = graph.invoke(    {"query": request.query},    config={        "callbacks": [langfuse_handler],        "run_name": "rag-graph"    })
# # ```

# # Here:

# # - `graph.invoke()` executes your graph.
# # - `config` passes runtime configuration.
# # - `callbacks` attaches Langfuse's callback handler.
# # - `run_name` identifies the execution.

# # ## **2. What happens when you pass callbacks?**

# # ```
# # "callbacks": [langfuse_handler]
# # ```

# # LangGraph/LangChain emits lifecycle events during execution. The callback handler listens to supported events and forwards them to Langfuse.

# # For example:

# # **LangGraph execution**

# # Retriever Node

# # Retrieval events

# # Generation Node

# # LLM call events

# # Guardrail Nodes

# # Tracked events when instrumented

# # Callback events → Langfuse observations

# # This lets you inspect execution traces, timings, model usage, and errors where the relevant instrumentation provides them.

# # ## **3. What if you remove callbacks?**

# # Without:

# # ```
# # config={"callbacks": [langfuse_handler]}
# # ```

# # Your graph can still execute normally, but this callback handler won't automatically capture the LangGraph/LangChain execution events.

# # Your manually created Langfuse root observation can still exist:

# # ```
# # with langfuse.start_as_current_observation(...):
# # ```

# # So callbacks and root observation serve different purposes:

# # | Feature                        | Purpose                                               |
# # | ------------------------------ | ----------------------------------------------------- |
# # | `start_as_current_observation` | Creates your explicit parent/root observation         |
# # | `propagate_attributes`         | Propagates session and trace attributes               |
# # | `CallbackHandler`              | Captures supported graph/chain/model lifecycle events |
# # | `graph.invoke()`               | Actually executes the graph                           |

# # **In short:** callbacks are for observability and tracing, not for making the graph run or changing its RAG logic.

# # If you'd like, I can explain how LangGraph callbacks propagate from the parent graph into individual nodes and nested LLM calls.

# router=APIRouter(
#     prefix="/chat", tags=["chat"])

# langfuse=get_client()
# langfuse_handler=CallbackHandler()

# def stream_response(text:str)->Iterator[str]:
#     for word in text.split(" "):
#         yield word+" "
#         time.sleep(0.02)

# @router.post("")
# def chat(request:ChatRequest)->StreamingResponse:
#     with langfuse.start_as_current_observation(
#       as_type="span",
#       name="chat-response",
#       input=request.query
#     ) as root_span:
#         with propagate_attributes(
#             # session_id=request.session_id,
#             trace_name="chat-response"
#         ):
#             try:
#                 print(request.query)
#                 result=graph.invoke({"query":request.query},config={"callbacks":[langfuse_handler],"run_name":"rag-graph"})
#                 # result=graph.invoke({"query":request.query})
#                 print(result)
#             except Exception as e:
#                 logger.error(f"[chat] grpah invocation failed:{e}")
#                 root_span.update(level="ERROR",status_message=str(e))
#                 raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,detail="Failed to process the chat request") from e

#         response_text=result['response']
#         root_span.update(output=response_text)
#     return StreamingResponse(stream_response(response_text),media_type="text/plain")


# def natural_sort_key(filename: str) -> list[int | str]:
#     return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", filename)]

# @router.get("/files", response_model=UploadedFilesResponse)
# def list_uploaded_files() -> UploadedFilesResponse:
#     try:
#         records = vs.get(include=["metadatas"])
#     except Exception as e:
#         logger.error(f"[chat] failed to read vector store: {e}")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="Failed to retrieve uploaded files.",
#         ) from e
#     filenames = sorted(
#         {
#             Path(meta["source"]).name
#             for meta in records["metadatas"]
#             if meta and meta.get("source")
#         },
#         key=natural_sort_key,
#     )
#     return UploadedFilesResponse(
#         collection=app_params.collection_name,
#         unique_files=len(filenames),
#         filenames=filenames,
#     )

import re
import time
from collections.abc import Iterator
from pathlib import Path

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler

from app.clients import logger
from app.rag_workflow_with_guardrails import graph
from app.vector_store import app_params, vs

from api.schemas import ChatRequest, UploadedFilesResponse

router = APIRouter(prefix="/chat", tags=["chat"])

langfuse = get_client()
langfuse_handler = CallbackHandler()


def stream_response(text: str) -> Iterator[str]:
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.02)


@router.post("")
async def chat(request: ChatRequest) -> StreamingResponse:
    # Serves the guardrailed graph (app/rag_workflow_with_guardrails.py):
    # input/retrieval/output guardrail nodes wrapped around retrieve ->
    # augmentation -> generation, with canned fallback messages on a trip.
    # The plain graph (app/rag_workflow.py) is kept for evaluation only.
    #
    # Root span sets explicit input/output for Langfuse instead of letting
    # the raw graph state become the trace I/O -- that state carries
    # non-serializable objects (e.g. ChatPromptTemplate) and internal fields
    # no one needs to see at the trace level.
    with langfuse.start_as_current_observation(
        as_type="span",
        name="chat-response",
        input=request.query,
    ) as root_span:
        with propagate_attributes(
            session_id=request.session_id,
            trace_name="chat-response",
        ):
            try:
                result =await graph.ainvoke(
                    {"query": request.query},
                    config={"callbacks": [langfuse_handler], "run_name": "rag-graph"},
                )
            except Exception as e:
                logger.error(f"[chat] graph invocation failed: {e}")
                root_span.update(level="ERROR", status_message=str(e))
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to process chat request.",
                ) from e
        response_text = result["response"]
        root_span.update(output=response_text)
    return StreamingResponse(stream_response(response_text), media_type="text/plain")


def natural_sort_key(filename: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", filename)]


@router.get("/files", response_model=UploadedFilesResponse)
def list_uploaded_files() -> UploadedFilesResponse:
    try:
        records = vs.get(include=["metadatas"])
    except Exception as e:
        logger.error(f"[chat] failed to read vector store: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve uploaded files.",
        ) from e
    filenames = sorted(
        {
            Path(meta["source"]).name
            for meta in records["metadatas"]
            if meta and meta.get("source")
        },
        key=natural_sort_key,
    )
    return UploadedFilesResponse(
        collection=app_params.collection_name,
        unique_files=len(filenames),
        filenames=filenames,
    )