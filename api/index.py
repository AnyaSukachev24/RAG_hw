from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv

# --- IMPORTS FROM YOUR FILES ---
# We import the prompt text from your adjacent file
from api.prompt import SYS_PROMPT

# --- LIBRARIES ---
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

# --- 1. LOAD SECRETS ---
# This loads the .env file when running locally.
# On Vercel, it does nothing (Vercel injects variables automatically).
load_dotenv()

MY_OPENAI_KEY = os.getenv("OPENAI_API_KEY")
MY_BASE_URL = os.getenv("OPENAI_API_BASE_URL")
MY_PINECONE_KEY = os.getenv("PINECONE_API_KEY")

# Check if keys are missing
if not MY_OPENAI_KEY or not MY_PINECONE_KEY:
    print("⚠️ WARNING: API Keys are missing. Check your .env file.")

# --- 2. CONFIGURATION ---
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ted-talks")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "RPRTHPB-text-embedding-3-small")
GEN_MODEL = os.getenv("CHAT_MODEL_NAME", "RPRTHPB-gpt-5-mini")

CHUNK_SIZE = 1024
OVERLAP_RATIO = 0.2
TOP_K = 5

app = FastAPI()

# --- 3. INITIALIZE CLIENTS ---
# We use a global initialization pattern
embeddings = OpenAIEmbeddings(
    model=EMBED_MODEL,
    api_key=MY_OPENAI_KEY,
    base_url=MY_BASE_URL
)

vectorstore = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings,
    pinecone_api_key=MY_PINECONE_KEY
)

chat_model = ChatOpenAI(
    model=GEN_MODEL,
    api_key=MY_OPENAI_KEY,
    base_url=MY_BASE_URL
)

# --- 4. DATA MODELS ---
class QueryRequest(BaseModel):
    question: str

# --- 5. ENDPOINTS ---

@app.get("/api/stats")
def get_stats():
    return {
        "chunk_size": CHUNK_SIZE,
        "overlap_ratio": OVERLAP_RATIO,
        "top_k": TOP_K,
        "temp": MY_BASE_URL
    }

@app.post("/api/prompt")
def query_endpoint(request: QueryRequest):
    user_question = request.question
    
    # A. Retrieve
    try:
        results = vectorstore.similarity_search_with_score(user_question, k=TOP_K)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database Error: {str(e)}")
    
    context_text = ""
    context_data_list = []
    
    for doc, score in results:
        context_text += f"---\n{doc.page_content}\n"
        context_data_list.append({
            "talk_id": doc.metadata.get("talk_id", "Unknown"),
            "title": doc.metadata.get("title", "Unknown"),
            "chunk": doc.page_content,
            "score": score
        })

    # [cite_start]B. Construct Messages using imported SYS_PROMPT [cite: 46-51]
    messages = [
        SystemMessage(content=SYS_PROMPT),
        HumanMessage(content=f"Context:\n{context_text}\n\nQuestion: {user_question}")
    ]

    # C. Generate
    try:
        ai_response = chat_model.invoke(messages)
        final_answer = ai_response.content
    except Exception as e:
        return {"error": f"Model Error: {str(e)}"}

    # D. Return
    return {
        "response": final_answer,
        "context": context_data_list,
        "Augmented_prompt": {
            "System": SYS_PROMPT,
            "User": f"Context:\n{context_text}\n\nQuestion: {user_question}"
        }
    }