"""
Parallel Wikipedia Processing Script

This script allows processing different Wikipedia file ranges in parallel
across multiple GPUs or processes for faster indexing.

Based on the original embed.py and embed4.py scripts.
"""

import os
import uuid
from langchain_core.documents import Document
import tqdm
from chromadb.utils import embedding_functions
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from chromadb.api.types import EmbeddingFunction
from langchain.text_splitter import RecursiveCharacterTextSplitter
import json
import pickle
from tqdm import tqdm
import argparse

class ChromaEmbeddingsAdapter(Embeddings):
    """Adapter to use ChromaDB embedding functions with LangChain"""
    def __init__(self, ef: EmbeddingFunction):
        self.ef = ef

    def embed_documents(self, texts):
        return self.ef(texts)

    def embed_query(self, query):
        return self.ef([query])[0]

def process_wiki_range(input_files, mappings_file, output_chunks, device="cuda:0", 
                      persist_dir=None, chunk_size=500, chunk_overlap=20):
    """Process a specific range of Wikipedia files"""
    
    # Initialize embedding function
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2", 
        device=device
    )
    
    # Initialize vector store (optional - can use Chroma as backup)
    if persist_dir:
        vector_store = Chroma(
            collection_name="Wikipedia",
            embedding_function=ChromaEmbeddingsAdapter(sentence_transformer_ef),
            persist_directory=persist_dir,
        )
    
    # Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    # Load mappings
    with open(mappings_file, "rb") as f:
        mappings = pickle.load(f)
    
    # Process input files
    documents = []
    cnt = 0
    
    for input_file in input_files:
        if not os.path.exists(input_file):
            print(f"Warning: {input_file} not found, skipping...")
            continue
            
        print(f"Processing {input_file}")
        with open(input_file, "r", encoding="utf-8") as infile:
            for line in tqdm(infile, desc=f"Processing {os.path.basename(input_file)}", unit="line"):
                try:
                    record = json.loads(line.strip())
                    text = record.get("text", "")
                    title = record.get("title", "")
                    revid = record.get("id", "")
                    
                    if text == "" or (revid, "enwiki") not in mappings:
                        continue
                        
                    metadata = {
                        "title": title,
                        "revid": revid,
                        "qid": mappings[(revid, "enwiki")],
                        "lang": "enwiki"
                    }
                    
                    documents.append(Document(page_content=text, metadata=metadata))
                    cnt += 1
                    
                except json.JSONDecodeError:
                    print(f"Skipping invalid JSON line: {line.strip()}")
                except KeyError:
                    print(f"KeyError for {title}, {revid}")
                    continue
    
    print(f"Processed {len(documents)} documents")
    
    # Chunk documents
    chunked_documents = []
    for doc in tqdm(documents, desc="Splitting documents"):
        chunks = text_splitter.split_text(doc.page_content)
        for chunk in chunks:
            chunked_documents.append(
                Document(page_content=chunk, metadata=doc.metadata)
            )
    
    # Save chunks
    print(f"Saving {len(chunked_documents)} chunks to {output_chunks}")
    with open(output_chunks, "wb") as f:
        pickle.dump(chunked_documents, f)
    
    # Add to vector store if specified
    if persist_dir:
        texts = [doc.page_content for doc in tqdm(chunked_documents, desc="Extracting text")]
        metadatas = [doc.metadata for doc in tqdm(chunked_documents, desc="Extracting metadata")]
        
        batch_size = 1000
        for i in tqdm(range(0, len(texts), batch_size), desc="Adding to vector store"):
            batch_texts = texts[i:i+batch_size]
            batch_metadatas = metadatas[i:i+batch_size]
            vector_store.add_texts(texts=batch_texts, metadatas=batch_metadatas)
    
    return len(chunked_documents)

def main():
    parser = argparse.ArgumentParser(description="Process Wikipedia files in parallel")
    parser.add_argument("--input_files", nargs="+", required=True,
                       help="List of Wikipedia JSON files to process")
    parser.add_argument("--mappings_file", type=str, required=True,
                       help="Path to enwiki_pageid_qid_mapping.pkl")
    parser.add_argument("--output_chunks", type=str, required=True,
                       help="Output pickle file for chunked documents")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="CUDA device to use")
    parser.add_argument("--persist_dir", type=str,
                       help="Directory to persist Chroma vector store")
    parser.add_argument("--chunk_size", type=int, default=500,
                       help="Text chunk size")
    parser.add_argument("--chunk_overlap", type=int, default=20,
                       help="Text chunk overlap")
    
    args = parser.parse_args()
    
    total_chunks = process_wiki_range(
        args.input_files,
        args.mappings_file,
        args.output_chunks,
        args.device,
        args.persist_dir,
        args.chunk_size,
        args.chunk_overlap
    )
    
    print(f"Processing complete! Generated {total_chunks} chunks")

if __name__ == "__main__":
    main()