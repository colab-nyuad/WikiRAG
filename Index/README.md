# WikiRAG Vector Database Indexing Scripts

This directory contains scripts for building the Wikipedia Vector Database used by WikiRAG for dense passage retrieval. The process involves extracting all Wikipedia articles from the latest dump, cleaning wikitext into text-only format, chunking, embedding, and loading into a vector store. This process is time-consuming, particularly the data preparation phase.

While you can recompute from the latest dump using the scripts below, you can also use the precomputed artifacts from the paper, available in the [Google Drive folder](https://drive.google.com/drive/folders/1-_JHhn6_Uopj4Uy2ZNcerHI3rqVjGU8t?usp=drive_link).

### Expected Directory Structure
```
WikiRAG/
├── Index/
│   ├── enwiki_pageid_qid_mapping.pkl                       # QID to PageID mappings
│   ├── wiki_00, wiki_01, ... wiki_18                       # Extracted articles
│   └── chunks/                                             # Processed chunks ready for VectorDB
│       ├── wiki_00-04_full.pkl
│       ├── wiki_05-09_full.pkl
│       ├── wiki_10-14_full.pkl
│       └── wiki_15-18_full.pkl
```

## Data Processing Pipeline

### 1. `run_extraction.sh` - Wikipedia Dump Processing
This script uses WikiExtractor to process Wikipedia XML dumps into JSON files. **This is the first step** that creates the `wiki_XX` files used by all other scripts. While the script can handle multiple languages, we focus only on English (enwiki). You should expect around 18 files for enwiki.

**Requirements:**
- WikiExtractor: `pip install wikiextractor`
- Wikipedia XML dumps: `{lang}wiki-latest-pages-articles.xml.bz2` (to be downloaded separately)
  - English Wikipedia dump used in the paper (rename accordingly): [enwiki-20240920-pages-articles-multistream.xml.bz2](https://academictorrents.com/details/2f404a46276fa175fc455a8a008ebd8980b9decf) (23.96GB)

**Usage:**
```bash
./run_extraction.sh
```

**Parameter details:**
- `-ns 0`: Process only main namespace articles
- `--json`: Output in JSON line format
- `-b 1G`: Create files up to 1GB each
- `--processes 32`: Use 32 parallel processes

### 2. `wikipedia_indexer.py` - Main Indexing Pipeline
This script reads, chunks, and embeds all Wikipedia articles. Since it is the most time-consuming step, we generate a pickle file for efficient loading into the target vector database.

**Example Usage:**
```bash
python wikipedia_indexer.py \
    --input_files wiki_00 wiki_01 wiki_02 \
    --mappings_file enwiki_pageid_qid_mapping.pkl \
    --output_chunks chunks/wiki_00-02_full.pkl \
    --milvus_uri "http://localhost:19530" \
    --collection_name "wikipedia"
```

**Key Parameters:**
- `--input_files`: List of Wikipedia JSON files to process
- `--mappings_file`: Page ID to Wikidata QID mapping file
- `--output_chunks`: Output file for processed chunks
- `--chunk_size`: Text segment size (default: 500 characters)
- `--chunk_overlap`: Overlap between segments (default: 20 characters)
- `--chunks_only`: Only create chunks without building vector store

### 3. `parallel_processor.py` - Multi-GPU Processing (in progress)
If you have multiple GPUs, this script can process different Wikipedia files in parallel across multiple GPUs.

**Usage:**
```bash
# Process files 00-04 on GPU 0
python parallel_processor.py \
    --input_files wiki_00 wiki_01 wiki_02 wiki_03 wiki_04 \
    --mappings_file enwiki_pageid_qid_mapping.pkl \
    --output_chunks chunks/wiki_00-04_full.pkl \
    --device cuda:0

# Process files 05-09 on GPU 1  
python parallel_processor.py \
    --input_files wiki_05 wiki_06 wiki_07 wiki_08 wiki_09 \
    --mappings_file enwiki_pageid_qid_mapping.pkl \
    --output_chunks chunks/wiki_05-09_full.pkl \
    --device cuda:1
```
etc. 

### 4. `milvus_production.py` - Production Database Builder
Once the embeddings are computed and pickled, this script loads the pre-processed chunks into the Milvus database.

**Usage:**
```bash
python milvus_production.py \
    --uri "http://localhost:19530" \
    --collection "wikipedia" \
    --chunks_dir "chunks" \
    --batch_size 10000
```

### 5. `zilliz_migration.py` - Cloud Migration
For cloud deployment, this script migrates your local Milvus database to Zilliz Cloud for production use.

**Environment Variables:**
```bash
export ZILLIZ_ENDPOINT="https://your-endpoint.zilliz.com"
export ZILLIZ_API_KEY="your-api-key"
```

**Usage:**
```bash
python zilliz_migration.py \
    --local_uri "http://localhost:19530" \
    --local_collection "wikipedia" \
    --cloud_collection "wikipedia" \
    --batch_size 15000
```
