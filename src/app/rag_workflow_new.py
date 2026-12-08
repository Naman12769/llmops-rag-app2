from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from pathlib import Path
from dotenv import load_dotenv
import os
from config.config import params_config
# import os
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from langfuse import get_client
from dotenv import load_dotenv
from langchain_core.documents import Document

# load the api keys
load_dotenv()

app_params=params_config.rag_app

langfuse = get_client()

system_prompt = langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label=app_params.prompt_label
)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

REPO_ROOT=Path(__file__).resolve().parent.parent.parent
PROCESSED_TRANSCRIPT_DIR=REPO_ROOT/"data"/"processed"
VECTOR_STORE_DIR=REPO_ROOT/"saved_embeddings"

# Initialize Gemini chat model
llm = ChatGoogleGenerativeAI(
    model=app_params.llm,
    api_key=api_key,
    temperature=0.2,
    max_tokens=500
)

# Initialize Gemini embedding model
embedder = GoogleGenerativeAIEmbeddings(
    model=app_params.embedding_model,
    google_api_key=api_key,
    output_dimensionality=app_params.embedding_dimensions
)

chunk_size=app_params.chunk_size
chunk_overlap=app_params.chunk_overlap

def upsert_documents(chunk_size:int,chunk_overlap:int):
    loader=DirectoryLoader(path=PROCESSED_TRANSCRIPT_DIR.as_posix(),loader_cls=TextLoader,show_progress=True)

    docs=loader.load()

    chunker=RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=app_params.tokenizer_encoding,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks=chunker.split_documents(docs)

    vs=Chroma(collection_name=app_params.collection_name,embedding_function=embedder,persist_directory=VECTOR_STORE_DIR.as_posix())

    vs.add_documents(chunks)
    return vs
    
def load_knowledge_base():
    vs=Chroma(collection_name=app_params.collection_name,embedding_function=embedder,persist_directory=VECTOR_STORE_DIR.as_posix())
    return vs

if VECTOR_STORE_DIR.exists():
    vs=load_knowledge_base()

else:
    vs=upsert_documents(chunk_size,chunk_overlap)

retriever=vs.as_retriever(search_type=app_params.search_type,search_kwargs={"k":app_params.k})

from typing import TypedDict,Literal
from langgraph.graph import StateGraph,START,END

class RAGState(TypedDict):
    query: str
    retrieved_docs: list[Document]
    context: str
    prompt: ChatPromptTemplate
    response: str


def retrieval(state:RAGState)->dict:
    query=state["query"]
    retrieved_docs=retriever.invoke(query)
    state["retrieved_docs"]=[doc for doc in retrieved_docs]
    state["context"]="\n\n".join(
        doc.page_content for doc in retrieved_docs
    )
    return {"retrieved_docs":state["retrieved_docs"],"context":state["context"]}

def augmentation(state:RAGState)->dict:
    prompt=ChatPromptTemplate.from_messages([
        ("system",system_prompt.prompt),
        ("user","Answer the following question based on the context below. If the answer is not contained within the text below, say 'I don't know.'\n\nContext:\n{context}\n\nQuestion: {query}")
    ])
    state["prompt"]=prompt
    return {"prompt":state["prompt"]}

def generation(state:RAGState)->dict:
    query=state["query"]
    context=state["context"]
    prompt=state["prompt"]
    rag_chain=prompt | llm | StrOutputParser()
    response=rag_chain.invoke({"query":query,"context":context})
    return {"response":response}

graph_builder=StateGraph(RAGState)
graph_builder.add_node("retrieval",retrieval)
graph_builder.add_node("augmentation",augmentation)
graph_builder.add_node("generation",generation)

graph_builder.add_edge(START,"retrieval")
graph_builder.add_edge("retrieval","augmentation")
graph_builder.add_edge("augmentation","generation")
graph_builder.add_edge("generation",END)

graph=graph_builder.compile()



# response=graph.invoke({"query":"what is llm"})
# print(response)