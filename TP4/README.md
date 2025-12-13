# Text Classification with Generative Models

This practical work explores using generative language models for text classification tasks, comparing their performance with traditional task-specific models.

## Overview

This notebook investigates whether generative models are effective for classification tasks and how to measure their success. The project uses the `rotten_tomatoes` dataset containing 50,000 movie reviews with sentiment labels (positive or negative).

## Key Topics

- Using task-specific models (RoBERTa) for text classification
- Comparing generative models with traditional classification approaches
- Evaluating classification model performance
- Understanding when to use generative models vs. task-specific models

## Technologies Used

- **Transformers (Hugging Face)**: Pre-trained models including RoBERTa
- **PyTorch**: Deep learning framework
- **Datasets (Hugging Face)**: Dataset loading and management
- **NumPy**: Numerical operations
- **tqdm**: Progress bars for long-running operations

## Structure

The notebook follows this workflow:
1. Loading the Rotten Tomatoes dataset
2. Using a task-specific RoBERTa model for sentiment classification
3. Running inference on the test set
4. Evaluating model performance
5. Comparing approaches

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Launch Jupyter Notebook:
```bash
jupyter notebook
```

3. Open `text_classification_generative_models.ipynb`

## Usage

Run the cells sequentially. The notebook demonstrates how to use pre-trained models for classification and provides insights into the effectiveness of different approaches.

## Dataset

The Rotten Tomatoes dataset contains movie reviews with binary sentiment labels, making it ideal for comparing classification approaches.

