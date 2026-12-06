## **Live demo:**
### **https://riivvuu-chat-with-pdf-streamlit-app-uex2oh.streamlit.app/**

# Conversational RAG System: Chat with your PDF

A Retrieval-Augmented Generation (RAG) app built with Streamlit, LangChain, Hugging Face embeddings, FAISS and the GroqCloud API. Upload one or more PDFs and ask questions in a multi-turn conversation. Answers cite the file and page they came from, and a "Sources used" panel shows the retrieved chunks.

## Key Features

* **Model selection:** gpt-oss-20b for fast responses (the default), gpt-oss-120b for harder questions.
* **History-aware retrieval:** follow-up questions are rewritten into standalone queries using the conversation history before searching the index.
* **Per-page citations:** each PDF page is indexed as its own document with `source` and `page` metadata. The answer cites `(Filename, p. X)`, and the Sources panel lists the retrieved chunks from that metadata.
* **LaTeX and code rendering:** math is rendered as LaTeX and code appears in highlighted blocks.
* **Embeddings on CPU:** documents are embedded with sentence-transformers on the machine running the app (no embedding API calls).

## Technology Stack
* **Frontend:** Streamlit
* **PDF parsing:** pypdf
* **Orchestration:** LangChain (classic chains: `create_history_aware_retriever`, `create_retrieval_chain`)
* **Vector database:** FAISS
* **Embeddings:** all-MiniLM-L6-v2
* **LLM hosting:** GroqCloud via ChatGroq

## Local Setup
1. Prerequisites:
    Python 3.12+
    A GroqCloud account and API key (free at https://console.groq.com).

2. Installation:
    Clone the repository and install the dependencies:
    **Bash**

        git clone https://github.com/Riivvuu/Chat-with-PDF-Streamlit
        cd Chat-with-PDF-Streamlit
        pip install -r requirements.txt

3. Configuration:
    Create a `.streamlit/secrets.toml` file in the project folder and add your key:
    **TOML**

        GROQ_API_KEY = "your_GroqCloud_API_Key_here"

4. Running the app:

        streamlit run app.py

## How it works

1. **Ingestion:** each PDF page with extractable text becomes one document (`source`, `page`). Pages are then split into 1000-character chunks with 200-character overlap.
2. **Vector store:** chunks are embedded with all-MiniLM-L6-v2 and stored in an in-memory FAISS index.
3. **Retrieval:** on follow-up questions, the LLM first rewrites the question into a standalone query using the chat history (the first question of a chat is searched as-is). The top 3 chunks are retrieved.
4. **Generation:** the chunks, tagged with file and page, are placed in the prompt. The model is instructed to answer only from them and to cite `(Filename, p. X)`.

## Evaluation

A 12-question evaluation over 2 course PDFs (`Week 1.pdf`, `Week 2 Java.pdf`, not included in this repo): 6 factual, 2 which-document, 2 summary, 2 not-in-document. Questions and expected pages are in `eval_questions.json`.

**Setup:** Model: openai/gpt-oss-20b (the demo default; gpt-oss-120b was not evaluated), k=3. The priority document was left at its default (Week 1.pdf), which favours Week 1 on the which-document questions. Q8 is not a clean test of document selection; Q7 was answered correctly despite the bias. Answers were run and scored by hand. Retrieval is scored by the pages the answer cited, not by the retriever's raw output, so the cited-page rows are a proxy for retrieval."

| # | Type | Question | Expected | Cited | Key facts | Grounded | Result |
|---|------|----------|----------|-------|-----------|----------|--------|
| 1 | factual | Java primitive types | W2 p4, 7 | W2 p4, 7 | 8/8 | ⚠️ added bit sizes, IEEE-754 | Correct |
| 2 | factual | Why `main` is static | W2 p2 | W2 p2 | 2/2 | ✅ | Correct |
| 3 | factual | do-while vs while | W2 p9 | W2 p8 | 2/2 | ✅ | Correct, wrong page cited |
| 4 | factual | Call by value vs reference | W1 p8 | W1 p8 | 4/4 | ✅ | Correct |
| 5 | factual | Subtyping vs inheritance | W1 p16 | W1 p16 | 2/2 | ✅ | Correct |
| 6 | factual (hard) | Bytes per primitive type | W2 p5 (image) | none | 0/8 | ✅ abstained | Fail: table is an image |
| 7 | which-doc | Reading input with Scanner | W2 p16-17 | W2 p17 | 3/3 | ⚠️ added next(), nextDouble(), close() | Correct |
| 8 | which-doc | Heap vs stack | W1 p9-10 | W1 p9 | 3/3 | ⚠️ added performance and fragmentation rows | Correct |
| 9 | summary | OOP main ideas | W1 p14-16 | W1 p14, 21 | 4/4 | ✅ | Correct |
| 10 | summary | Control-flow constructs | W2 p8-11 | W2 p8-9 | 4/5 (no `break`) | ⚠️ unclear: for-loop details may be mis-cited or from model knowledge | Partial |
| 11 | not-in-doc | Lambda expressions | none | none | n/a | ✅ | Correct refusal |
| 12 | not-in-doc | HashMap collisions | none | none | n/a | ✅ | Correct refusal |

| Metric | Result |
|--------|--------|
| Answerable questions (10) | 8 correct, 1 partial (Q10), 1 failed (Q6) |
| Key-fact recall (mean over answerable) | 88% (98% excluding Q6) |
| Correct source cited | 9/9 (Q6 gave no citation) |
| Correct page cited | 8/9 |
| Abstention on out-of-scope questions | 2/2 |
| Answers with unsupported extra content | 3 confirmed (Q1, Q7, Q8), 1 unclear (Q10) |

With only 12 questions, these numbers are indicative, not a benchmark.

## Known Limitations

- **Images are not read (no OCR):** text is extracted with pypdf, so image-only pages and tables or figures embedded as images are invisible to the app. Q6 fails for this reason: the byte-size table on Week 2 p5 is an image, and the model answered that the notes do not list sizes.
- **Retrieval depth:** only the top 3 chunks are retrieved, so broad "summarize everything" questions see a small slice of the documents.
- **Priority document:** a hint in the prompt only. It does not weight retrieval, and it defaults to the first uploaded file.
- **Grounding leaks:** the model sometimes adds correct facts from its own knowledge (Q1, Q7, Q8). The prompt asks it to stay within the context, but this is not enforced.
- **Citation accuracy:** page numbers in the answer text are written by the LLM (Q3, Q10). Only the Sources panel is built from retrieval metadata.
- **Persistence:** the index lives in session memory and is rebuilt on refresh.
- **Privacy:** embeddings run on the machine hosting the app (Streamlit Cloud for the demo, so uploaded PDFs reach that server). Retrieved text and chat history are sent to the Groq API to generate answers.
- **Models:** depend on Groq's available models, which change over time.
- **Free-tier API:** if you hit a rate-limit message, wait a minute and retry.

## Planned Improvements
OCR or a vision pass for image content, citations generated in code from retrieval metadata, an LLM-judge faithfulness check, higher k or MMR for summary questions, priority-document weighting, an automated `run_eval.py` that logs retrieved pages, and tool-calling experiments.

## Project Structure

    app.py: Application logic and UI.
    eval_questions.json: The 12 evaluation questions with expected sources, pages and key facts.
    requirements.txt: Python dependencies.
    .streamlit/secrets.toml: (Local only) API key.
    README.md: Project documentation.

## License

Distributed under the MIT License. See LICENSE for more information.

