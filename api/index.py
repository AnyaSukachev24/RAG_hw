from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
import os
from langchain_pinecone import PineconeVectorStore
from api.prompt import SYS_PROMPT


def handler(request):
    body = request.json()
    question = body.get("question")

    if not question:
        return {"error": "question is required"}, 400

    embeddings = OpenAIEmbeddings(
        model=os.environ["EMBEDDING_MODEL"],
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_API_BASE_URL")
    )

    vectorstore = PineconeVectorStore(
        index_name=os.environ["PINECONE_INDEX_NAME"],
        embedding=embeddings,
        pinecone_api_key=os.environ["PINECONE_API_KEY"]
    )

    chat_model = ChatOpenAI(
        model=os.environ["CHAT_MODEL_NAME"],
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_API_BASE_URL")
    )

    result = processe_query(question, vectorstore, chat_model)
    return result

def processe_query(user_question, vectorstore, chat_model, score_threshold=0.45, top_k=20):
    # A. Retrieve Context
    print(f"Searching for: {user_question}")
    results = vectorstore.similarity_search_with_score(user_question, k=top_k)
    results = sorted(results, key=lambda x: x[1], reverse=True)
    filtered = [(doc, score) for doc, score in results if score >= score_threshold]
    
    if len(filtered) < top_k // 2:
        filtered = results[:top_k // 2]
    
    context_text = ""
    context_data_list = []
    
    for doc, score in filtered:
        context_text += f"---\n{doc.page_content}\n"
        context_data_list.append({
            "title": doc.metadata.get("title", "Unknown"),
            "chunk": doc.page_content,
            "score": score
        })
    messages = [
        SystemMessage(content=SYS_PROMPT),
        HumanMessage(content=f"Context:\n{context_text}\n\nQuestion: {user_question}")
    ]

    # D. Generate Answer
    try:
        ai_response = chat_model.invoke(messages)
        final_answer = ai_response.content
    except Exception as e:
        final_answer = f"Error: {e}"

    # E. Return Result
    return {
        "response": final_answer,
        "context": context_data_list,
        "Augmented_prompt": {
            "System": SYS_PROMPT,
            "User": user_question
        }
    }






if __name__ == "__main__":
    load_dotenv()
    data_path = "ted_talks_en.csv"
    indx_name = os.environ.get("PINECONE_INDEX_NAME", "ted-talks")
    embeddings = OpenAIEmbeddings(
        model=os.environ.get("EMBEDDING_MODEL"),
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("OPENAI_API_BASE_URL")
        )
    pc = Pinecone(
            api_key=os.environ.get("PINECONE_API_KEY"),
            environment=os.environ.get("PINECONE_ENVIRONMENT")
        )
    
    INGEST = False
    if INGEST:
        chunks = load_and_chunk(data_path)
        pc_index = create_index(pc, indx_name)
        index_data(chunks, pc_index, pc, indx_name, embeddings)
    else:
        assert indx_name in pc.list_indexes().names(), \
            f"Pinecone index '{indx_name}' does not exist. Run INGEST=True first."
        vectorstore = PineconeVectorStore(
            index_name=indx_name,
            embedding=embeddings,
            pinecone_api_key=os.environ["PINECONE_API_KEY"]
        )
        # Set up retrieval parameters
        score_threshold = 0.45
        top_k = 20
        chat_model_name = os.environ.get("CHAT_MODEL_NAME")
        chat_model = ChatOpenAI(
            model=chat_model_name,          
            api_key=os.environ.get("OPENAI_API_KEY")    ,
            base_url=os.environ.get("OPENAI_API_BASE_URL"),
        )
        # Example query
        user_question = input("Enter your question: ").strip()
        if not user_question:
            print("No question provided.")
        else:
            res = processe_query(user_question, vectorstore, chat_model, score_threshold, top_k)
            print("Answer:")
            print(res["response"])



    

