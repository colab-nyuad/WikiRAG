"""
Wikipedia Article Indexer for Milvus

This script processes raw Wikipedia articles, chunks them, and builds the initial
vector database. This is the main data processing pipeline for WikiRAG.

Required input files:
- Wikipedia article files (JSON format): wiki_00, wiki_01, etc.
- enwiki_pageid_qid_mapping.pkl: Mapping from Wikipedia page IDs to Wikidata QIDs

Output:
- Chunked document pickle files: wiki_XX-XX_full.pkl
- Local Milvus vector database
"""

import os
import uuid
from langchain_core.documents import Document
import tqdm
import random
import pickle
import json
import argparse
from tqdm import tqdm
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_mappings(mappings_file):
    """Load Wikipedia page ID to Wikidata QID mappings"""
    with open(mappings_file, "rb") as f:
        mappings = pickle.load(f)
    return mappings

def process_wikipedia_files(input_files, mappings, limit=None):
    """Process Wikipedia JSON files and extract documents with metadata"""
    documents = []
    cnt = 0
    
    for input_file in input_files:
        print(f"Processing {input_file}")
        if not os.path.exists(input_file):
            print(f"Warning: {input_file} not found, skipping...")
            continue
            
        with open(input_file, "r", encoding="utf-8") as infile:
            for line in tqdm(infile, desc=f"Processing {os.path.basename(input_file)}", unit="line"):
                try:
                    # Parse JSON line
                    record = json.loads(line.strip())
                    text = record.get("text", "")
                    title = record.get("title", "")
                    revid = record.get("id", "")
                    
                    # Skip if no text or missing mapping
                    if text == "" or (revid, "enwiki") not in mappings:
                        continue
                    
                    qid = mappings[(revid, "enwiki")]
                    
                    metadata = {
                        "title": title,
                        "revid": revid,
                        "qid": qid,
                        "lang": "enwiki"
                    }
                    
                    documents.append(Document(page_content=text, metadata=metadata))
                    cnt += 1
                    
                    if limit and cnt >= limit:
                        print(f"Reached limit of {limit} documents")
                        return documents
                        
                except json.JSONDecodeError:
                    print(f"Skipping invalid JSON line: {line.strip()}")
                except KeyError as e:
                    print(f"KeyError: {e} for line: {line[:100]}")
                    continue
    
    print(f"Processed {len(documents)} documents")
    return documents

def chunk_documents(documents, chunk_size=500, chunk_overlap=20):
    """Split documents into smaller chunks for vector indexing"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    chunked_documents = []
    for doc in tqdm(documents, desc="Splitting documents"):
        chunks = text_splitter.split_text(doc.page_content)
        for chunk in chunks:
            chunked_documents.append(
                Document(page_content=chunk, metadata=doc.metadata)
            )
    
    print(f"Created {len(chunked_documents)} chunks from {len(documents)} documents")
    return chunked_documents

def build_vector_store(chunked_documents, uri="./wikipedia.db", collection_name="wikipedia", 
                      model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                      batch_size=1000):
    """Build Milvus vector store from chunked documents"""
    
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    
    # Initialize Milvus vector store
    vector_store = Milvus(
        embedding_function=embeddings,
        connection_args={"uri": uri},
        collection_name=collection_name,
        auto_id=True
    )
    
    # Extract texts and metadata
    texts = [doc.page_content for doc in tqdm(chunked_documents, desc="Extracting text")]
    metadatas = [doc.metadata for doc in tqdm(chunked_documents, desc="Extracting metadata")]
    
    # Add to vector store in batches
    print(f"Adding {len(texts)} chunks to vector store in batches of {batch_size}")
    for i in tqdm(range(0, len(texts), batch_size), desc="Adding to vector store"):
        batch_texts = texts[i:i+batch_size]
        batch_metadatas = metadatas[i:i+batch_size]
        vector_store.add_texts(texts=batch_texts, metadatas=batch_metadatas)
    
    return vector_store

def main():
    parser = argparse.ArgumentParser(description="Build Wikipedia vector index for WikiRAG")
    parser.add_argument("--input_files", nargs="+", required=True,
                       help="List of Wikipedia JSON files to process")
    parser.add_argument("--mappings_file", type=str, required=True,
                       help="Path to enwiki_pageid_qid_mapping.pkl")
    parser.add_argument("--output_chunks", type=str, 
                       help="Output pickle file for chunked documents")
    parser.add_argument("--milvus_uri", type=str, default="./wikipedia.db",
                       help="Milvus database URI")
    parser.add_argument("--collection_name", type=str, default="wikipedia",
                       help="Milvus collection name")
    parser.add_argument("--model_name", type=str, 
                       default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                       help="Embedding model name")
    parser.add_argument("--chunk_size", type=int, default=500,
                       help="Text chunk size")
    parser.add_argument("--chunk_overlap", type=int, default=20,
                       help="Text chunk overlap")
    parser.add_argument("--batch_size", type=int, default=1000,
                       help="Batch size for vector store insertion")
    parser.add_argument("--limit", type=int,
                       help="Limit number of documents to process (for testing)")
    parser.add_argument("--chunks_only", action="store_true",
                       help="Only create chunks, don't build vector store")
    
    args = parser.parse_args()
    
    # Load mappings
    print(f"Loading mappings from {args.mappings_file}")
    mappings = load_mappings(args.mappings_file)
    print(f"Loaded {len(mappings)} page ID mappings")
    
    # Process Wikipedia files
    documents = process_wikipedia_files(args.input_files, mappings, args.limit)
    
    # Chunk documents
    chunked_documents = chunk_documents(documents, args.chunk_size, args.chunk_overlap)
    
    # Save chunks if output file specified
    if args.output_chunks:
        print(f"Saving chunks to {args.output_chunks}")
        with open(args.output_chunks, "wb") as f:
            pickle.dump(chunked_documents, f)
    
    # Build vector store unless chunks_only mode
    if not args.chunks_only:
        print("Building vector store...")
        vector_store = build_vector_store(
            chunked_documents, 
            args.milvus_uri, 
            args.collection_name,
            args.model_name,
            args.batch_size
        )
        
        # Test query
        print("Testing vector store with sample query...")
        results = vector_store.similarity_search_with_score(
            "What is artificial intelligence?", k=3
        )
        for i, (res, score) in enumerate(results):
            print(f"Result {i+1} (score={score:.3f}): {res.page_content[:100]}... [{res.metadata}]")
    
    print("Wikipedia indexing complete!")

if __name__ == "__main__":
    main()