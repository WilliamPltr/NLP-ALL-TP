# Clustering and Topic Modeling

This practical work explores text clustering and topic modeling techniques using language models on research paper abstracts from ArXiv.

## Overview

This notebook demonstrates how to cluster and topic model text data, which is particularly useful for understanding research landscapes, identifying trends, and organizing large collections of documents. The project uses the ArXiv NLP dataset containing abstracts from research papers.

## Key Topics

- Text clustering using semantic embeddings
- Topic modeling with BERTopic
- Dimensionality reduction techniques (UMAP)
- Embedding models for semantic similarity
- Visualization of high-dimensional embeddings

## Technologies Used

- **Sentence Transformers**: Generating semantic embeddings optimized for similarity tasks
- **BERTopic**: Topic modeling library built on top of transformers
- **UMAP**: Dimensionality reduction for visualization
- **Datasets (Hugging Face)**: Loading the ArXiv dataset
- **DataMapPlot**: Interactive visualization of embeddings

## Structure

The notebook follows a traditional text clustering pipeline:

1. **Embedding**: Transform documents into numerical embeddings using sentence transformers
2. **Dimensionality Reduction**: Compress embeddings using UMAP
3. **Clustering**: Identify semantically related document clusters
4. **Topic Modeling**: Extract topics from clusters using BERTopic
5. **Visualization**: Create interactive visualizations of the results

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Launch Jupyter Notebook:
```bash
jupyter notebook
```

3. Open `clustering_and_topic_modeling.ipynb`

## Usage

Run the cells sequentially. The notebook demonstrates the complete pipeline from raw text to clustered and topic-modeled results with visualizations.

## Dataset

The ArXiv NLP dataset contains abstracts and titles from research papers, making it an ideal use case for clustering and topic modeling to understand research trends and identify related work.

## Notes

- Choose embedding models optimized for semantic similarity (check the [embedding benchmark](https://huggingface.co/spaces/mteb/leaderboard))
- Dimensionality reduction involves a trade-off between compression and information retention
- The notebook uses `thenlper/gte-small` as a lightweight embedding model suitable for various hardware configurations

