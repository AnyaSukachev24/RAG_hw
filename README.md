
A Retrieval-Augmented Generation (RAG) application that answers questions about TED talks using semantic search and LLM-powered responses.

## Project Structure

### `/api` Folder
The main API implementation containing the FastAPI backend:
- **`index.py`** - Main application file with FastAPI endpoints
  - `GET /api/stats` - Returns RAG pipeline configuration (chunk size, overlap ratio, top-k)
  - `POST /api/prompt` - Accepts a question and returns an augmented response with context sources
- **`prompt.py`** - System prompt definition for the language model

### `data.ipynb` Notebook
Used for **hyperparameter tuning and RAG pipeline optimization**. This notebook:
- Loads and processes TED talk transcripts
- Tests different chunking strategies (chunk size, overlap)
- Experiments with embedding and generative models
- Validates and refines retrieval quality before deployment
- Uploads optimized chunks to the Pinecone vector database

### `test.py` Script
An automated testing script that validates the deployed API:
- Tests the `/api/stats` endpoint to verify configuration
- Sends sample questions to `/api/prompt` to test end-to-end functionality
- Displays retrieved context sources and their similarity scores
- Useful for debugging and monitoring the production API

## Requirements
See `requirements.txt` for all dependencies. Key packages include:
- FastAPI
- LangChain (core, OpenAI, Pinecone integration)
- Pinecone (vector database)
- Pydantic (data validation)

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set up environment variables in `.env`:
   ```
   OPENAI_API_KEY=your_key
   OPENAI_API_BASE_URL=your_base_url
   PINECONE_API_KEY=your_key
   PINECONE_INDEX_NAME=ted-talks
   EMBEDDING_MODEL=RPRTHPB-text-embedding-3-small
   CHAT_MODEL_NAME=RPRTHPB-gpt-5-mini
   ```

3. Test the API:
   ```bash
   python test.py
   ```

