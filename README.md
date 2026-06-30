# NASA Mission Intelligence — RAG with self-evaluation

Language models are dangerous in a professional setting not because of what they don't know, but because of how confidently they invent what they don't know. This project answers questions about NASA missions — Apollo 11, Apollo 13, Challenger — using **only verified documents**, and then **measures whether its own answers are trustworthy**.

It's a complete Retrieval-Augmented Generation (RAG) pipeline: instead of letting the model improvise, it retrieves the relevant source documents first and answers strictly from them — then scores the answer for faithfulness and relevance.

## How it works
1. **Embedding pipeline** (`embedding_pipeline.py`) — chunks the NASA documents, generates OpenAI embeddings, and stores them in a ChromaDB vector database, with metadata extracted per mission.
2. **Retrieval** (`rag_client.py`) — semantic search over the vector store, with optional metadata filtering, formatting the retrieved passages into structured context.
3. **LLM client** (`llm_client.py`) — an OpenAI chat wrapper with a domain system prompt and conversation history; answers grounded in the retrieved context.
4. **Evaluation** (`ragas_evaluator.py`) — scores each answer with **RAGAS** metrics: faithfulness (is it grounded in the sources?), answer relevancy, and context precision.
5. **Chat interface** (`chat.py`) — a Streamlit app to ask questions and see the grounded answer alongside its evaluation, in real time.

## Why it matters
In business, a confident-sounding chatbot is a liability. What's useful is an AI that answers from *your* data and whose trustworthiness can be **measured**, not assumed. That's the difference between an opinion and a fact.

## Stack
ChromaDB (vector DB) · OpenAI embeddings + chat · semantic retrieval · RAGAS evaluation · Streamlit · ~1,100 lines of Python.

## Data
The source documents are public NASA mission transcripts and reports (Apollo 11, Apollo 13, Challenger). They are not bundled here to keep the repo lightweight; point the embedding pipeline at your own `data_text/` folder. The vector store (`chroma_db_openai/`) is generated locally and is intentionally git-ignored.

## Run it
```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-key"
python embedding_pipeline.py     # build the vector store
streamlit run chat.py            # ask questions
```

---

*Completed as part of the Udacity Generative AI Fundamentals nanodegree (ND608), "Large Language Models and Text Generation". Project 2 of a series of AI/agent projects.*
