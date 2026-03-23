# PolicyGPT - AI Product Assistant

An AI-powered chatbot that helps field mechanics quickly access product documentation using natural language queries and retrieval-augmented generation (RAG).

## Features

- 🤖 **AI-Powered Q&A**: Ask questions about maintenance, troubleshooting, and specifications
- 📄 **Document Processing**: Automatically chunks PDFs by chapters/sections for better context
- 🔍 **Semantic Search**: Uses OpenAI embeddings and Chroma vector database for intelligent retrieval
- 💬 **Conversational Interface**: Built with Streamlit for an intuitive chat experience

## Prerequisites

- Python 3.11 or higher
- `uv` package manager ([install uv](https://docs.astral.sh/uv/getting-started/installation/))
- OpenAI API key

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <repository-url>
cd pwc
```

### 2. Install Dependencies

```bash
uv sync
```

This will install all dependencies defined in `pyproject.toml`.

### 3. Configure Environment Variables

Create a `.env` file in the project root directory:

```bash
cp .env.example .env  # or create manually
```

Add your OpenAI API key:

```
OPENAI_API_KEY=your_openai_api_key_here
```

### 4. Prepare Data

Place your PDF documents in the `data/` folder:

```
pwc/
├── data/
│   ├── document1.pdf
│   ├── document2.pdf
│   └── ...
├── src/
├── notebooks/
├── persist/
└── ...
```

### 5. Initialize the RAG Collection

Before running the Streamlit app, initialize the Chroma vector database:

```bash
uv run python src/init_rag.py
```

This will:
- Read all PDFs from the `data/` folder
- Split them by chapters/sections
- Create embeddings using OpenAI
- Store them in `persist/manual_collection`

**Note**: This step only needs to be run once, or when you add new documents.

### 6. Run the Streamlit App

```bash
uv run streamlit run src/app.py
```

The app will be available at `http://localhost:8501`

## Project Structure

```
pwc/
├── data/                          # Place your PDF documents here
├── persist/                       # Chroma vector database storage
│   └── manual_collection/         # Generated collection
├── notebooks/
│   └── chroma_notebook.ipynb      # Development notebook
├── src/
│   ├── app.py                     # Main Streamlit app entry point
│   ├── rag.py                     # RAG logic and document processing
│   ├── init_rag.py                # Collection initialization script
│   ├── pages/
│   │   ├── default_page.py        # Home page
│   │   └── documentation_page.py  # Q&A chatbot page
│   └── utils/
│       ├── documentation_retriever_utils.py
│       └── product_explainer_utils.py
├── pyproject.toml                 # Project configuration and dependencies
├── .env                           # Environment variables (create this)
└── README.md
```

## Usage

1. **Start the app**: Run `uv run streamlit run src/app.py`
2. **Navigate to "Documentation Q&A"** tab
3. **Ask questions** about your documents in natural language
4. **Get answers** with relevant context from your technical manuals

### Example Queries

- "How do I perform routine maintenance?"
- "What are the troubleshooting steps for error code 565?"
- "What is error e10?"

## Dependencies

Main dependencies (see `pyproject.toml` for versions):

- **LangChain**: Document processing and RAG pipeline
- **Chroma**: Vector database for embeddings
- **OpenAI**: LLM and embeddings
- **Streamlit**: Web UI
- **PyPDF2**: PDF processing