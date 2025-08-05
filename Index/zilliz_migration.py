"""
Zilliz Cloud Migration Script

Migrates Milvus vector database from local server to Zilliz Cloud.
Useful for deploying the vector database to a managed cloud service.

Environment Variables Required:
- ZILLIZ_ENDPOINT: Zilliz cloud endpoint URL
- ZILLIZ_API_KEY: Zilliz cloud API key
"""

from pymilvus import connections, Collection, MilvusClient
import time
import os
import argparse

def main():
    parser = argparse.ArgumentParser(description="Migrate Milvus data to Zilliz Cloud")
    parser.add_argument("--local_uri", type=str, default="http://localhost:19530",
                       help="Local Milvus server URI")
    parser.add_argument("--local_collection", type=str, default="LangChainCollection",
                       help="Local collection name")
    parser.add_argument("--cloud_collection", type=str, default="wikipedia",
                       help="Cloud collection name")
    parser.add_argument("--dimension", type=int, default=384,
                       help="Vector dimension")
    parser.add_argument("--batch_size", type=int, default=15000,
                       help="Batch size for migration")
    
    args = parser.parse_args()
    
    # Get Zilliz credentials from environment
    zilliz_endpoint = os.getenv("ZILLIZ_ENDPOINT")
    zilliz_api_key = os.getenv("ZILLIZ_API_KEY")
    
    if not zilliz_endpoint or not zilliz_api_key:
        raise ValueError("Please set ZILLIZ_ENDPOINT and ZILLIZ_API_KEY environment variables")
    
    # Initialize clients
    local_client = MilvusClient(uri=args.local_uri)
    zilliz_client = MilvusClient(uri=zilliz_endpoint, token=zilliz_api_key)
    
    # Create cloud collection (drop if exists)
    if zilliz_client.has_collection(collection_name=args.cloud_collection):
        print(f"Dropping existing collection: {args.cloud_collection}")
        zilliz_client.drop_collection(collection_name=args.cloud_collection)
        
    print(f"Creating cloud collection: {args.cloud_collection}")
    zilliz_client.create_collection(
        collection_name=args.cloud_collection,
        dimension=args.dimension,
        auto_id=True
    )
    
    # Migration loop
    offset = 0
    last_pk = None
    total_migrated = 0
    
    print(f"Starting migration from {args.local_collection} to {args.cloud_collection}")
    
    while True:
        start_time = time.time()
        
        # Fetch batch from local Milvus
        batch = local_client.query(
            collection_name=args.local_collection, 
            filter=f"pk > {last_pk}" if last_pk is not None else "",
            output_fields=["*"],  # Fetch all fields
            limit=args.batch_size
        )
        
        if not batch:
            break  # Stop if no more data
        
        # Insert batch into Zilliz Cloud
        insert_result = zilliz_client.insert(args.cloud_collection, batch)
        end_time = time.time()
        
        total_migrated += len(batch)
        print(f"Migrated {len(batch)} records in {end_time - start_time:.2f}s (Total: {total_migrated})")
        
        offset += args.batch_size
        last_pk = batch[-1]["pk"]
    
    print(f"Migration complete! Total records migrated: {total_migrated}")

if __name__ == "__main__":
    main()