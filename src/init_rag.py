import os
from pathlib import Path
from rag import load_files, load_chroma_collection
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Get the project root directory (parent of src/)
PROJECT_ROOT = Path(__file__).parent.parent
DATA_FOLDER = PROJECT_ROOT / "data"
PERSIST_DIRECTORY = PROJECT_ROOT / "persist"

def init_collection():
    """Initialize Chroma collection from documents in data/ folder"""
    collection_name = "manual_collection"
    persist_directory = str(PERSIST_DIRECTORY)
    
    # Create persist directory if it doesn't exist
    os.makedirs(persist_directory, exist_ok=True)
    
    # Load all documents from data folder
    data_folder = str(DATA_FOLDER)
    all_documents = []
    
    print(f"Data folder: {data_folder}")
    print(f"Data folder exists: {os.path.exists(data_folder)}")
    
    if os.path.exists(data_folder):
        files_in_folder = os.listdir(data_folder)
        print(f"Files in data folder: {files_in_folder}")
        
        for filename in files_in_folder:
            filepath = os.path.join(data_folder, filename)
            if os.path.isfile(filepath):
                try:
                    print(f"Loading {filename}...")
                    # Enable chapter-based chunking by default
                    docs = load_files(filepath, chunk_by_chapters=True)
                    all_documents.extend(docs)
                    print(f"  ✓ Split into {len(docs)} chapter(s)/section(s)")
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
                    import traceback
                    traceback.print_exc()
    
    if not all_documents:
        print("No documents found in data/ folder")
        return
    
    print(f"\nTotal documents to add: {len(all_documents)}")
    
    # Create Chroma collection
    embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
    
    collection_path = os.path.join(persist_directory, collection_name)
    os.makedirs(collection_path, exist_ok=True)
    
    print(f"Creating collection at: {collection_path}")
    
    collection = Chroma.from_documents(
        documents=all_documents,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory
    )
    
    # Explicitly persist the collection to disk
    collection.persist()
    
    print(f"✅ Collection '{collection_name}' created successfully!")
    print(f"   Documents added: {len(all_documents)}")
    print(f"   Collection count: {collection._collection.count()}")
    print(f"   Collection persisted to: {persist_directory}")
    
    return collection

if __name__ == "__main__":
    init_collection()