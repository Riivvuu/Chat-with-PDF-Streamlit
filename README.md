## **Live demo:**
### **https://riivvuu-chat-with-pdf-streamlit-app-uex2oh.streamlit.app/**

# Agentic RAG System: Chat with your PDF

An advanced, agent-driven Retrieval-Augmented Generation (Agentic RAG) system built with Streamlit, LangChain, Hugging Face, and GroqCloud API. This application allows users to upload multiple PDF documents and engage in a context-aware conversation with specialized AI models, including the reasoning-heavy gpt-oss-120b.

## Key Features

* **Multi-Model Selection:** Switch between gpt-oss-20b for fast responses, and gpt-oss-120b for deep reasoning tasks.
* **Agentic Retrieval:** Uses a "History-Aware Retriever" that rephrases user queries based on conversation context to ensure the AI always finds the most relevant information.
* **Source Citation:** The assistant explicitly mentions which document it is referencing.
* **Scientific & Technical Ready:** Full support for LaTeX mathematical rendering and syntax-highlighted code blocks.
* **Local Embeddings:** Efficient document indexing using sentence-transformers running locally on the CPU for better privacy and lower latency.

## Technology Stack
* **Frontend:** Streamlit
* **Orchestration:** LangChain (v1.0 patterns)
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Embeddings:** all-MiniLM-L6-v2 (Local)
* **LLM Hosting:** ChatGroq

## Local Setup
1. Prerequisites-
    Python 3.9+
    A GroqCloud Account and API Token (available for free at https://console.groq.com).

2. Installation
    Clone the repository and install the dependencies:
    **Bash**

        git clone https://github.com/Riivvuu/Chat-with-PDF-Streamlit
        cd Chat-with-PDF-Streamlit
        pip install -r requirements.txt
        

3. Configuration
    Create a .streamlit/secrets.toml file in the project folder and add your GroqCloud API token:
    **Ini, TOML**

        GROQ_API_KEY = "your_GroqCloud_API_Key_here"

4. Running the App
    Launch the Streamlit server:
    **Bash**

        streamlit run app.py

## How it works

1. **Ingestion**: Documents are split into 1000-character chunks with a 200-character overlap to preserve context.
2. **Vector Store**: Chunks are converted into numerical embeddings using all-MiniLM-L6-v2 and stored in a FAISS index for lightning-fast search.
3. **Agentic Loop**: The system uses a "History-Aware Retriever" to refine user queries before searching, ensuring the AI finds the most relevant "slices" of information.

## Known Limitations

- **Retrieval depth:** Only the top 3 chunks are retrieved, so broad
  "summarize everything" questions see a small slice of the documents.
- **Priority document:** Currently a prompt hint and ordering only; it does
  not weight retrieval.
- **Scanned PDFs:** No OCR; image-only PDFs produce no text.
- **Tables/figures/links:** Extracted as plain text and may be noisy.
- **Persistence:** The index is held in session memory and rebuilt on refresh.
- **Privacy:** Embeddings run locally, but retrieved text is sent to the
  Groq API to generate answers.
- **Models:** Depend on Groq's available models, which change over time.
- **Evaluation:** No formal accuracy evaluation yet (planned).
- **Free-tier API:** if you hit a rate-limit message, please wait a minute.

## Planned Improvements
Per-page citations, per-file retrieval, an evaluation set, and
tool-calling experiments.

## Project Structure

    app.py: The main application logic and UI.
    requirements.txt: List of Python dependencies.
    .streamlit/secrets.toml: (Local only) Secure storage for API keys.
    README.md: Project documentation.

## License

Distributed under the MIT License. See LICENSE for more information.
