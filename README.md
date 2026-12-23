# 📚 RAG PDF Chatbot
## 🚀 Live Demo

**[Try the RAG PDF Chatbot](https://rag-pdf-chatbot-sigma.vercel.app)**

An AI-powered Retrieval-Augmented Generation (RAG) application that allows users to upload PDFs and ask questions about their contents.

### Cloud Deployment Features

- Browser-based PDF extraction and text chunking
- Semantic search using 384-dimensional embeddings
- Context-aware answer generation using Groq
- Page references and retrieved source passages
- Markdown-formatted responses
- Password-protected API
- Rate limiting — 10 requests per minute per IP
- Serverless deployment on Vercel

### Implementation Versions

- [Python + Streamlit](https://github.com/harinikallail/rag-pdf-chatbot/tree/main)
- [JavaScript + Vercel](https://github.com/harinikallail/rag-pdf-chatbot/tree/vercel-deployment)

**Note:** The live demo requires an access password. Contact me for demo access.

A Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions using natural language.

The application retrieves relevant document chunks using semantic search and generates context-grounded answers using a cloud-based Large Language Model.
## Application Demo

![RAG PDF Chatbot Demo](demo.png)
## Features

- Dynamic PDF upload and text extraction
- Text chunking with overlapping windows
- 384-dimensional sentence embeddings
- FAISS vector similarity search
- LLM-powered answer generation
- Page references and retrieved source inspection
- Similarity scores
- Streamlit web interface
- Model and embedding caching
- Secure API key configuration using environment variables

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyPDF | PDF text extraction |
| Sentence Transformers | Embedding generation |
| FAISS | Vector similarity search |
| Groq | LLM inference |
| GPT-OSS-20B | Answer generation |
| Streamlit | Web interface |
| Python-dotenv | Environment variable management |

## Architecture

```mermaid
flowchart TD
    A[Upload PDF] --> B[Extract Text]
    B --> C[Text Chunking]
    C --> D[Generate Embeddings]
    D --> E[FAISS Index]
    F[User Question] --> G[Question Embedding]
    G --> E
    E --> H[Retrieve Top 3 Chunks]
    H --> I[Augmented Prompt]
    F --> I
    I --> J[Groq LLM]
    J --> K[Answer and Sources]
```

## Installation

Clone the repository and navigate to the project folder.

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project directory:

```text
GROQ_API_KEY=your_api_key_here
```

Obtain an API key from https://console.groq.com/.

Run the application:

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Project Structure

```text
rag-pdf-chatbot/
├── app.py
├── pdf_reader.py
├── chunking.py
├── embeddings.py
├── retrieval.py
├── llm_test.py
├── rag.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Key Concepts Learned

- Retrieval-Augmented Generation
- Semantic search
- Vector embeddings
- Cosine similarity
- Top-K retrieval
- Prompt augmentation
- LLM grounding
- API integration
- Caching
- Environment variable management

## Limitations

- Supports text-based PDFs; scanned documents require OCR.
- Answers depend on retrieval quality and LLM accuracy.
- Requires internet access for Groq inference.
- Retrieved document excerpts are sent to Groq.
- Fixed-size chunking may split sentences.

## Future Improvements

- Conversational memory
- Hybrid search
- Cross-encoder reranking
- Persistent vector storage
- Multiple PDF support
- Automated RAG evaluation

## Author

Harini Valson

Built as a hands-on project to understand RAG fundamentals from scratch without relying on LangChain.
