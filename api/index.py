from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
import os
from langchain_pinecone import PineconeVectorStore
from .prompt import SYS_PROMPT



def handler(request):
    return {"status": "ok"} 

