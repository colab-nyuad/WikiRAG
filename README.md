# WikiRAG

![WikiRAG Architecture](assets/WikiRAG.png)
*Overview of the WikiRAG framework with the complete pipeline from query input to final answer generation.*

## General Information

WikiRAG is a comprehensive framework for knowledge graph completion and evaluation derived from Wikidata and Wikipedia. This project introduces **Wikidata5M-RE**, an updated version of the popular Wikidata5M dataset, along with novel retrieval-augmented generation techniques for link prediction.

The framework addresses key limitations in existing knowledge graph completion benchmarks by:
- **Updating stale datasets**: Refreshing the 2020 Wikidata5M dataset to reflect a recent Wikidata state (2025)
- **Enriching with full textual content**: Integrating complete Wikipedia articles with dense passage retrieval
- **Introducing RAG-based methods**: Novel approach combining structured knowledge with deep text analysis

## Dataset Statistics

### Wikidata5M-RE vs Original Wikidata5M

| Setting      | Split   | Entities  | Relations | Triples    | Change from Original |
|--------------|---------|-----------|-----------|------------|---------------------|
| **Transductive** | Train   | 4,594,485 | 822       | 30,671,047 | +49% (vs 20,614,279) |
|              | Valid   | 4,594,485 | 822       | 4,769      | -8% (vs 5,163)       |
|              | Test    | 4,594,485 | 822       | 4,779      | -7% (vs 5,133)       |
| **Inductive**    | Train   | 4,579,609 | 822       | 30,492,490 | +49% (vs 20,496,514) |
|              | Valid   | 7,374     | 199       | 6,137      | -8% (vs 6,699)       |
|              | Test    | 7,475     | 201       | 6,349      | -8% (vs 6,894)       |

## WikiRAG Architecture Overview

WikiRAG combines traditional knowledge graph embedding methods with retrieval-augmented generation to achieve superior link prediction performance. The framework consists of five main components:

1. **Candidate Selection**: Base KGC model generates top-K entity candidates
2. **Pseudo-Question Generation**: LLM converts candidate triples into natural language queries
3. **Dense Passage Retrieval**: Semantic search over Wikipedia corpus using embeddings
4. **Evidence Summarization**: LLM distills retrieved passages into concise factual summaries
5. **Reasoning & Answer Generation**: Final LLM reasoning with self-consistency and weighted voting

## Performance Results

### WikiRAG Comparison with KGC baselines (Wikidata5M Test Set for fairness)

| Model Type | Method | MRR | Hits@1 | Hits@3 | Hits@10 |
|-----------|--------|-----|--------|--------|---------|
| **Structure-based** | ComplEx | 30.1 | 24.5 | 33.1 | 39.7 |
| | RotatE | 29.0 | 23.4 | 32.2 | 39.0 |
| **Text-based** | SimKGC | 35.8 | 31.3 | 37.6 | 44.1 |
| | KGT5 | 30.0 | 26.7 | 31.8 | 36.5 |
| **RAG-based** | **WikiRAG** | -- | **40.6** | **44.7** | **49.7** |

## Data Downloads

### Complete WikiRAG Dataset

Download all required data files from: **[WikiRAG Data Repository](https://drive.google.com/drive/folders/1-_JHhn6_Uopj4Uy2ZNcerHI3rqVjGU8t?usp=drive_link)**

The repository contains three main directories:
- **`data/`**: Wikidata5M-RE dataset files (transductive & inductive splits)
- **`predictions/`**: Pre-computed KGC model predictions  
- **`labels/`**: Enhanced entity labels and descriptions

## Data Format

### Knowledge Graph
Follows Wikidata identifier conventions:
- **Entities**: Prefixed with `Q` (e.g., `Q42` for Douglas Adams)
- **Relations**: Prefixed with `P` (e.g., `P31` for "instance of")

Example triple:
```
Q22686	P39	Q11696  # Donald Trump, position held, President of the United States
```

### Dense Retrieval Corpus
Text segments from Wikipedia articles with embeddings for semantic search:
- **Size**: ~50 million text segments
- **Source**: 6+ million Wikipedia articles
- **Embedding model**: Paraphrase-Multilingual-MiniLM-L12-v2 (384-dim)
- **Segmentation**: 200 character segments with 50 character overlap

## Installation & Usage

### Prerequisites

**Additional System Requirements:**
- Redis server (optional, used for caching LLM responses)
- Milvus vector database (stores the Wikipedia index.)

**Python Dependencies:**
```bash
pip install torch transformers sentence-transformers
pip install langchain-core langchain-huggingface langchain-milvus
pip install redis milvus
pip install numpy scipy pandas
pip install ollama openai groq
```

**External Services:**
- Redis: `redis-server` running on localhost:6379
- Milvus: Vector database server on localhost:19530 (or configure URI)
- LLM APIs: Set environment variables for your chosen provider

### Environment Setup

Set up API keys as environment variables:
```bash
export OPENAI_API_KEY="your_openai_key"
export GROQ_API_KEY="your_groq_key" 
export LAMBDA_API_KEY="your_lambda_key"
export MILVUS_URI="http://localhost:19530"  # Optional, defaults to localhost
```

### Required Data Files

Download and organize files as follows:
```
WikiRAG/
├── data/
│   ├── Wikidata5M-RE_entity.txt
│   ├── Wikidata5M-RE_relation.txt
│   ├── Wikidata5M-RE_transductive_train.txt
│   ├── Wikidata5M-RE_transductive_valid.txt
│   ├── Wikidata5M-RE_transductive_test.txt
│   ├── Wikidata5M-RE_inductive_train.txt
│   ├── Wikidata5M-RE_inductive_valid.txt
│   └── Wikidata5M-RE_inductive_test.txt
├── labels/
│   ├── corrected_label.pkl
│   └── corrected_desc.pkl
├── predictions/
│   ├── WD_KGE_HEADS_TOP100.pkl
│   ├── WD_KGE_TAILS_TOP100.pkl
│   ├── WD_SIMKGC_HEADS_TOP100.pkl
│   └── WD_SIMKGC_TAILS_TOP100.pkl
└── WikiRAG.py
```

**All data files are available in the [WikiRAG Data Repository](https://drive.google.com/drive/folders/1-_JHhn6_Uopj4Uy2ZNcerHI3rqVjGU8t?usp=drive_link)**

Simply download the three folders (`data/`, `predictions/`, `labels/`) and maintain the same directory structure as shown above.

### Running WikiRAG

**Usage Format (Example):**
```bash
python WikiRAG.py \
    --backend openai \
    --model_param gpt-4 \
    --TOPK 5 \
    --TOPS 5 \
    --TOPC 5 \
    --TEMP 0.5 \
    --mode Forward \
    --debug \
    --refresh
```

**Command Line Arguments:**
- `--backend`: LLM backend (`openai`, `groq`, `ollama`, `lambda`)
- `--model_param`: Model name (e.g., `gpt-4`, `llama3.1:8b`)
- `--TOPK`: Number of candidate entities to consider (default: 5)
- `--TOPS`: Number of text segments to retrieve (default: 5)  
- `--TOPC`: Self-consistency iterations (default: 5)
- `--TEMP`: Temperature for LLM generation (default: 0.5)
- `--mode`: Prediction mode (`Forward` for tail, `Backward` for head)
- `--debug`: Enable verbose logging
- `--refresh`: Clear Redis cache

## Demonstration

A demonstration app is in development. An early prototype is accessible at:
[https://wikiclaim.streamlit.app/](https://wikiclaim.streamlit.app/)

<img src="assets/demo.png" alt="Demo Interface" width="400">

## Citation
```bibtex
@inproceedings{difallah2025wikirag,
  author = {Difallah, Djellel},
  title = {WikiRAG: Revisiting Wikidata KGC Datasets with Community Updates and Retrieval-Augmented Generation},
  booktitle = {KDD '25},
  pages = {5391–5401},
  year = {2025}
}
```