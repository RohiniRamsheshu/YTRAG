# YT-RAG — Retrieval-Augmented Generation Pipeline

YT-RAG is a Retrieval-Augmented Generation (RAG) project that explores document ingestion, text chunking, semantic embeddings, vector storage, and similarity-based retrieval for context-grounded question answering.

The project focuses on understanding the retrieval layer of a RAG system from document preprocessing through relevant-context retrieval.

## Architecture

```text
PDF Documents
      ↓
PyPDFLoader
      ↓
LangChain Documents + Metadata
      ↓
RecursiveCharacterTextSplitter
      ↓
Text Chunks
      ↓
SentenceTransformer
all-MiniLM-L6-v2
      ↓
384-Dimensional Dense Embeddings
      ↓
ChromaDB Vector Store
      ↓
User Query
      ↓
Query Embedding
      ↓
Vector Similarity Search
      ↓
Top-K Relevant Chunks
      ↓
Context for LLM Generation
```

## Retrieval Pipeline

### 1. Document Loading

PDF documents are loaded using LangChain's `PyPDFLoader`.

Metadata is preserved so retrieved chunks can be traced back to their original document and page.

### 2. Text Chunking

Documents are split using LangChain's `RecursiveCharacterTextSplitter`.

Current configuration:

```text
Chunk size:    1000 characters
Chunk overlap: 200 characters
```

The splitter attempts to preserve natural text boundaries using:

```text
Paragraph → Newline → Space → Character
```

The overlap helps preserve context that may span neighboring chunks.

### 3. Embedding Generation

The project uses the Sentence Transformer:

```text
all-MiniLM-L6-v2
```

The model converts each text chunk into a **384-dimensional dense embedding** representing its semantic information.

The same embedding model is used for both documents and user queries so they exist in the same vector space.

### 4. Vector Storage

Document embeddings are stored in **ChromaDB** together with their original text and metadata.

This allows the system to perform semantic vector retrieval rather than relying only on exact keyword matches.

### 5. Query Retrieval

When a user submits a query:

1. The query is converted into an embedding using `all-MiniLM-L6-v2`.
2. ChromaDB compares the query vector against stored document vectors.
3. The closest vectors are retrieved.
4. The corresponding document chunks and metadata are returned.

The current default retrieval configuration uses:

```text
Top-K = 5
```

### 6. Similarity Filtering

The retrieval layer supports a configurable similarity threshold.

The current prototype defaults to:

```text
score_threshold = 0.0
```

This means threshold filtering is currently permissive. A production version should tune the threshold using retrieval evaluation data.

## Tech Stack

- Python
- LangChain
- Sentence Transformers
- `all-MiniLM-L6-v2`
- ChromaDB
- LangGraph
- Groq / OpenAI integrations

## Why RAG?

Large Language Models rely primarily on knowledge learned during training and may not have access to private, domain-specific, or recently updated information.

RAG addresses this by retrieving relevant external information before generation.

Instead of relying only on the model's internal knowledge:

```text
Question
   ↓
Retrieve relevant knowledge
   ↓
Add knowledge to LLM context
   ↓
Generate grounded response
```

This also allows the knowledge base to be updated without retraining the language model.

## RAG vs Fine-Tuning

**RAG** is useful when the primary goal is providing an LLM with external or frequently changing knowledge.

**Fine-tuning** is more appropriate when the goal is changing model behavior or specializing the model for a particular task or output style.

The two techniques can also be combined.

## Current Limitations

This project is primarily a learning and prototyping implementation.

Current limitations include:

- Fixed chunk size and overlap.
- Fixed default Top-K retrieval.
- Similarity threshold defaults to `0.0`.
- Vector distance configuration should be explicitly defined and validated.
- No BM25-based keyword retrieval.
- No hybrid retrieval.
- No reranking stage.
- Retrieval parameters have not yet been systematically optimized using a labeled evaluation dataset.

## Future Improvements

### Hybrid Retrieval

Combine semantic vector retrieval with BM25 keyword retrieval:

```text
Query
 ├── Dense Vector Search
 └── BM25 Keyword Search
          ↓
      Combined Results
```

This could improve retrieval for queries involving both semantic meaning and exact terminology.

### Reranking

Add a cross-encoder reranker after initial retrieval:

```text
Initial Top-K
     ↓
Cross-Encoder Reranker
     ↓
Best Context
     ↓
LLM
```

### Retrieval Evaluation

Build a labeled question-document evaluation set and measure:

- Recall@K
- Mean Reciprocal Rank (MRR)
- Precision@K

### Generation Evaluation

For the complete RAG pipeline, evaluate:

- Faithfulness
- Answer relevance
- Correctness
- Unsupported/hallucinated claims

### Retrieval Parameter Tuning

Experiment with:

- Chunk size
- Chunk overlap
- Top-K
- Similarity threshold
- Embedding models

and select configurations based on measured retrieval performance rather than fixed values.

## Key Learning

This project helped me understand that RAG quality depends heavily on the retrieval pipeline.

Good generation starts with good context:

```text
Document Quality
      ↓
Chunking
      ↓
Embedding Quality
      ↓
Retrieval Quality
      ↓
Context Quality
      ↓
LLM Answer Quality
```

Improving retrieval is therefore just as important as selecting the downstream language model.
