from fastapi import FastAPI
from api.routers import chat,health,vector_store_2,debug

app=FastAPI(
    title="RAG App - Internal API"
)
app.include_router(chat.router)
app.include_router(health.router)
app.include_router(vector_store_2.router)
app.include_router(debug.router)