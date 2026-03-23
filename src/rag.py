import os
import re
import string
from openai import OpenAI 
from dotenv import load_dotenv
from PyPDF2 import PdfReader
import json
from datetime import datetime
from langchain_core.documents import Document
from typing import List, Optional, Tuple
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader, Docx2txtLoader, CSVLoader

load_dotenv()  # Load environment variables from .env


def clean_text(text: str, lowercase: bool = True, remove_punct: bool = False) -> str:
    """
    Cleans extracted text for preprocessing:
    - Lowercase (optional)
    - Remove line breaks, tabs
    - Remove punctuation (optional)
    - Normalize spaces
    """
    if not text:
        return ""
    
    # Convert to lowercase
    if lowercase:
        text = text.lower()

    # Replace newlines and tabs with space 
    text = text.replace("\n", " ").replace("\t", " ")
    
    if remove_punct:
        text = text.translate(str.maketrans("", "", string.punctuation))
    
    # Remove multiple spaces
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()

# -------------------------------
# Chapter-based document chunking
# -------------------------------
def detect_chapters_in_text(text: str) -> List[Tuple[int, str]]:
    """
    Detect chapter markers in text.
    Returns list of (position, chapter_title) tuples.
    
    Detects patterns like:
    - Chapter 1, Chapter 2, etc.
    - Section 1, Section 2, etc.
    - 1. Title, 2. Title, etc.
    """
    chapters = []
    
    # Pattern 1: "Chapter X" or "Section X"
    pattern1 = r'(?:chapter|section)\s+(\d+)[:\s-]*([^\n]*)'
    for match in re.finditer(pattern1, text, re.IGNORECASE):
        pos = match.start()
        title = match.group(2).strip()
        chapters.append((pos, f"Chapter {match.group(1)}: {title}"))
    
    # Pattern 2: Numbered sections like "1. Title", "2. Title"
    pattern2 = r'^(\d+)[.\)]\s+([^\n]+)'
    for match in re.finditer(pattern2, text, re.MULTILINE):
        pos = match.start()
        title = match.group(2).strip()
        if len(title) > 10:  # Ignore very short titles
            chapters.append((pos, f"Section {match.group(1)}: {title}"))
    
    # Sort by position and remove duplicates (keep unique positions)
    chapters = sorted(list({pos: title for pos, title in chapters}.items()))
    return chapters

def split_pdf_by_chapters(path: str) -> List[Document]:
    """
    Load a PDF and split it by chapters/sections.
    Falls back to single document if no chapters detected.
    
    Args:
        path: Path to the PDF file
        
    Returns:
        List of Document objects, one per chapter (or one per file if no chapters)
    """
    reader = PdfReader(path)
    policy_name = get_pdf_title(reader, os.path.basename(path))
    
    # Extract text with page information
    pages_text = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages_text.append((page_num, text))
    
    # Combine all text
    full_text = "\n".join(text for _, text in pages_text)
    
    # Detect chapters
    chapters = detect_chapters_in_text(full_text)
    
    if len(chapters) < 2:
        # No chapters detected, return as single document
        cleaned = clean_text(full_text, lowercase=True, remove_punct=False)
        return [Document(
            page_content=cleaned,
            metadata={
                "source": path,
                "policy_name": policy_name,
                "chapter": "Full Document",
                "chapter_num": 0
            }
        )]
    
    # Split by chapters
    documents = []
    chapter_positions = [pos for pos, _ in chapters]
    
    for i, (pos, chapter_title) in enumerate(chapters):
        # Get text from current chapter to next chapter
        start_pos = pos
        end_pos = chapter_positions[i + 1] if i + 1 < len(chapter_positions) else len(full_text)
        
        chapter_text = full_text[start_pos:end_pos]
        cleaned = clean_text(chapter_text, lowercase=True, remove_punct=False)
        
        if cleaned:  # Only add non-empty chapters
            documents.append(Document(
                page_content=cleaned,
                metadata={
                    "source": path,
                    "policy_name": policy_name,
                    "chapter": chapter_title,
                    "chapter_num": i
                }
            ))
    
    return documents if documents else [Document(
        page_content=clean_text(full_text, lowercase=True, remove_punct=False),
        metadata={
            "source": path,
            "policy_name": policy_name,
            "chapter": "Full Document",
            "chapter_num": 0
        }
    )]

# -------------------------------
# File loader
# -------------------------------
def load_files(path: str, chunk_by_chapters: bool = True) -> List[Document]:
    _, file_extension = os.path.splitext(path)
    file_extension = file_extension.lower()

    if file_extension == '.pdf':
        if chunk_by_chapters:
            return split_pdf_by_chapters(path)
        else:
            # Original behavior: single document per PDF
            reader = PdfReader(path)
            all_text = "".join((p.extract_text() or "") for p in reader.pages)
            cleaned = clean_text(all_text, lowercase=True, remove_punct=False)

            policy_name = get_pdf_title(reader, os.path.basename(path))

            return [Document(
                page_content=cleaned,
                metadata={
                    "source": path,
                    "policy_name": policy_name
                }
            )]


    elif file_extension == '.txt':
        docs = TextLoader(path, encoding='utf8').load()
        for d in docs:
            d.page_content = clean_text(d.page_content)
        return docs

    elif file_extension == '.docx':
        docs = Docx2txtLoader(path).load()
        for d in docs:
            d.page_content = clean_text(d.page_content)
        return docs
        
    elif file_extension == '.csv':
        docs = CSVLoader(path).load()
        for d in docs:
            d.page_content = clean_text(d.page_content)
        return docs

    else:
        raise ValueError(f"Unsupported file type: {file_extension}")

def get_pdf_title(reader: PdfReader, fallback_filename: str) -> str:
    """
    Extract title from PDF metadata, fallback to filename if missing.
    """
    if reader.metadata and "/Title" in reader.metadata:
        raw_title = reader.metadata["/Title"]
        if raw_title and raw_title.strip():
            return raw_title.strip().title()
    # fallback: clean from filename
    return extract_policy_name(fallback_filename)


def extract_policy_name(filename: str) -> str:
    """
    Extract a human-readable policy name from filename.
    Example: 'maternity_leave_policy.pdf' -> 'Maternity Leave Policy'
    """
    base = os.path.splitext(filename)[0]  # remove extension
    base = re.sub(r"[_\-]+", " ", base)   # replace separators with spaces
    base = re.sub(r"\s+", " ", base)      # normalize multiple spaces
    return base.strip().title()

    
# Load the collection
def load_chroma_collection(name: str, directory: str) -> Chroma:
    """
    Load an existing Chroma collection.

    Args:
        name (str): Name of the collection.
        directory (str): Directory where the collection is persisted (parent directory).

    Returns:
        Chroma: The loaded Chroma vectorstore.
    """
    collection_path = os.path.join(directory, name)
    if not os.path.exists(collection_path):
        raise ValueError(f"Collection '{name}' does not exist in '{directory}'.")

    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))

    # Use the parent directory as persist_directory, not the collection subdirectory
    collection = Chroma(
        collection_name=name,
        embedding_function=embeddings,
        persist_directory=directory  # This should be the parent, not collection_path
    )
    return collection

# Add documents to the collection
def add_documents_to_collection(collection: Chroma, new_documents: List[Document]) -> None:
    """
    Add new documents to an existing Chroma collection.

    Args:
        collection (Chroma): The Chroma vectorstore to add documents to.
        new_documents (List[Document]): List of new LangChain Document objects to add.
    """
    if not new_documents:
        print("No new documents to add.")
        return

    collection.add_documents(new_documents)
    collection.persist()
    print(f"Added {len(new_documents)} documents to the collection and persisted changes.")
    
# Load retriever from the collection
def load_retriever_from_collection(
    collection_name: str,
    search_type: str = "similarity_score_threshold",
    score_threshold: float = 0.3,
    top_k: int = 5
):
    """
    Load a retriever from a Chroma collection with configurable retrieval behavior.

    Args:
        collection_name (str): Name of the Chroma collection.
        search_type (str): Retrieval type (similarity_score_threshold or mmr).
        score_threshold (float): Minimum similarity score for retrieval.
        top_k (int): Number of documents to return.

    Returns:
        Retriever: Configured retriever.
    """

    # Load the persisted collection
    collection = load_chroma_collection(name=collection_name, directory="./persist")
    
    # Build retriever with configurable behavior
    retriever = collection.as_retriever(
        search_type=search_type,
        search_kwargs={
            "score_threshold": score_threshold,
            "k": top_k
        }
    )
    return retriever

# load retirever with metadata filtering
def load_retriever_with_metadata_from_collection(
    collection_name: str,
    search_type: str = "similarity_score_threshold",
    score_threshold: float = 0.3,
    top_k: int = 5,
    metadata_filter: dict = None
):
    """
    Load a retriever from a Chroma collection with configurable retrieval behavior
    and optional metadata filtering.

    Args:
        collection_name (str): Name of the Chroma collection.
        search_type (str): Retrieval type ("similarity_score_threshold" or "mmr").
        score_threshold (float): Minimum similarity score for retrieval.
        top_k (int): Number of documents to return.
        metadata_filter (dict): Optional filter, e.g. {"source": "assets/documents/vacation-policy.pdf"}

    Returns:
        Retriever: Configured retriever.
    """
    collection = load_chroma_collection(name=collection_name, directory="./persist")
    
    retriever = collection.as_retriever(
        search_type=search_type,
        search_kwargs={
            "score_threshold": score_threshold,
            "k": top_k,
            "filter": metadata_filter  # <-- apply metadata filter
        }
    )
    return retriever

# Retrieve with expanded queries
def retrieve_with_expanded_queries(
    collection_name: str,
    queries: List[str],
    search_type: str = "similarity_score_threshold",
    score_threshold: float = 0.3,
    top_k: int = 5,
    metadata_filter: dict = None
) -> List[Document]:
    """
    Retrieve relevant documents from a Chroma collection using one or more expanded queries.

    Args:
        collection_name (str): Name of the Chroma collection.
        queries (List[str]): List of queries, e.g., original query + expanded terms.
        search_type (str): Retrieval type ("similarity_score_threshold" or "mmr").
        score_threshold (float): Minimum similarity score.
        top_k (int): Number of documents to return per query.
        metadata_filter (dict): Optional metadata filter.

    Returns:
        List[Document]: Aggregated, deduplicated documents.
    """
    retriever = load_retriever_from_collection(
        collection_name=collection_name,
        search_type=search_type,
        score_threshold=score_threshold,
        top_k=top_k,
        metadata_filter=metadata_filter
    )
    
    results = []
    for q in queries:
        docs = retriever.get_relevant_documents(q)
        results.extend(docs)
    
    # Deduplicate by source or content
    unique_results = {d.metadata.get("source", d.page_content): d for d in results}
    return list(unique_results.values())

# Simple query expansion function
def expand_query(query: str, n_terms: int = 5) -> List[str]: 
    """ Use LLM to generate related terms for query expansion. """ 
    client = OpenAI() 
    prompt = f""" 
        Generate {n_terms} synonyms of the core word/phrase of the following query for use in document retrieval. 
        Keep them short, noun-phrases. Query: "{query}" """ 
    
    response = client.chat.completions.create( model="gpt-4o-mini", messages=[{"role":"user","content": prompt}], max_tokens=100 ) 
    text = response.choices[0].message.content.strip() 
    
    return [t.strip("-• ") for t in text.split("\n") if t.strip()] 
