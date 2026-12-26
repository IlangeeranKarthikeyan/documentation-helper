# LangChain Documentation Helper

A Streamlit chat app that answers questions about LangChain documentation. It retrieves relevant documentation from Pinecone, uses an OpenAI model to generate an answer, and displays the sources used.

## How it works

The project has two parts:

1. **Ingestion** (`ingestion.py`) reads the LangChain docs index at `https://docs.langchain.com/llms.txt`, finds the Python documentation links, and extracts their contents using Tavily.
2. **Indexing** splits the extracted pages into chunks (4,000 characters with 200 characters of overlap), creates embeddings with OpenAI `text-embedding-3-small`, and stores them in Pinecone.
3. **Question answering** (`backend/core.py`) exposes a retrieval tool to a LangGraph agent. For each question, the tool searches Pinecone for the four most relevant chunks. The OpenAI `gpt-5.2` model uses those chunks to answer and cite sources.
4. **User interface** (`main.py`) provides a Streamlit chat interface and a button to clear the current chat history.

## Prerequisites

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key with access to `gpt-5.2` and embeddings
- A Pinecone account and API key
- A Tavily API key (needed to run ingestion)

## Run locally

### 1. Clone the repository and install dependencies

```powershell
git clone https://github.com/IlangeeranKarthikeyan/documentation-helper.git
cd documentation-helper
uv sync
```

Run the following commands from the repository root (the directory containing `pyproject.toml`).

### 2. Configure environment variables

Create a `.env` file in the repository root, next to `pyproject.toml`:

```env
OPENAI_API_KEY=your-openai-api-key
PINECONE_API_KEY=your-pinecone-api-key
TAVILY_API_KEY=your-tavily-api-key
```

`OPENAI_API_KEY` and `PINECONE_API_KEY` are required by the chat app. `TAVILY_API_KEY` is required by the ingestion script. The application loads `.env` at startup. `.env` is ignored by Git; do not commit real API keys.

### 3. Create the Pinecone index

Before ingestion or chat, create a Pinecone index with:

- **Name:** `langchain-docs`
- **Dimension:** `1536`
- **Metric:** `cosine`

These settings match the `text-embedding-3-small` embeddings used by this project. A serverless index is suitable; choose a cloud and region available to your Pinecone account.

### 4. Ingest and index the documentation

```powershell
uv run python ingestion.py
```

The script extracts the LangChain Python documentation, splits it into chunks, embeds the chunks, and adds them to the `langchain-docs` index. This makes external API calls and may incur costs or be subject to provider rate limits.

The script adds vectors to the index each time it runs. Re-running it may add duplicate entries; use a clean index or clear the existing vectors before a full re-ingestion.

### 5. Start the chat app

```powershell
uv run streamlit run main.py
```

Open the local URL printed by Streamlit (usually <http://localhost:8501>) and ask a question. The index must contain ingested documents for retrieval to return useful results.

## Troubleshooting

- **Missing API key:** Check that `.env` is in the repository root and that the required key names match the examples above.
- **Index not found:** Create the Pinecone index named `langchain-docs` before running ingestion or the app.
- **Dimension mismatch:** The index must use dimension `1536` for `text-embedding-3-small`.
- **No useful sources returned:** Run ingestion successfully first, then check the Pinecone index for stored vectors.
