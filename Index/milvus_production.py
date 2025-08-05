"""
Production Milvus Vector Store Setup Script

This script loads pre-processed Wikipedia chunks and builds the Milvus vector database
used by WikiRAG for dense retrieval.

Required files:
- chunks/wiki_00-04_full.pkl
- chunks/wiki_05-09_full.pkl  
- chunks/wiki_10-14_full.pkl
- chunks/wiki_15-18_full.pkl
"""

import os
import uuid
from langchain_core.documents import Document
from tqdm import tqdm
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from langchain.text_splitter import RecursiveCharacterTextSplitter
import pickle
import argparse

def main():
    parser = argparse.ArgumentParser(description="Build Milvus vector database from Wikipedia chunks")
    parser.add_argument("--uri", type=str, default="http://localhost:19530", 
                       help="Milvus server URI")
    parser.add_argument("--collection", type=str, default="wikipedia", 
                       help="Collection name")
    parser.add_argument("--model", type=str, default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                       help="Embedding model name")
    parser.add_argument("--batch_size", type=int, default=10000,
                       help="Batch size for insertion")
    parser.add_argument("--chunks_dir", type=str, default="chunks",
                       help="Directory containing pickle chunk files")
    
    args = parser.parse_args()
    
    # Initialize embeddings
    if "nomic" in args.model:
        model_kwargs = {'trust_remote_code': True}
        embeddings = HuggingFaceEmbeddings(model_name=args.model, model_kwargs=model_kwargs)
    else:
        embeddings = HuggingFaceEmbeddings(model_name=args.model)
    
    # Initialize Milvus vector store
    vector_store = Milvus(
        embedding_function=embeddings,
        collection_name=args.collection,
        connection_args={"uri": args.uri},
        auto_id=True
    )
    
    # List of chunk files to load
    file_paths = [
        f"{args.chunks_dir}/wiki_00-04_full.pkl",
        f"{args.chunks_dir}/wiki_05-09_full.pkl", 
        f"{args.chunks_dir}/wiki_10-14_full.pkl",
        f"{args.chunks_dir}/wiki_15-18_full.pkl",
    ]
    
    # Load all chunked documents
    chunked_documents = []
    for file_path in file_paths:
        if os.path.exists(file_path):
            print(f"Loading {file_path}")
            with open(file_path, "rb") as f:
                data = pickle.load(f)
                chunked_documents.extend(data)
        else:
            print(f"Warning: {file_path} not found, skipping...")
    
    print(f"Total documents loaded: {len(chunked_documents)}")
    
    # Extract texts and metadata
    texts = [doc.page_content for doc in tqdm(chunked_documents, desc="Extracting text from chunks")]
    metadatas = [doc.metadata for doc in tqdm(chunked_documents, desc="Extracting metadata from chunks")]
    
    # Add data to vector store in batches
    print(f"Adding {len(texts)} documents to Milvus in batches of {args.batch_size}")
    for i in tqdm(range(0, len(texts), args.batch_size), desc="Adding to vector store"):
        batch_texts = texts[i:i+args.batch_size]
        batch_metadatas = metadatas[i:i+args.batch_size]
        vector_store.add_texts(texts=batch_texts, metadatas=batch_metadatas)
    
    print("Milvus vector database build complete!")

if __name__ == "__main__":
    main()