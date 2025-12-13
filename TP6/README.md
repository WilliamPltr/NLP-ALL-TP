# Fine-tuning Llama 3.2 on Medical Dataset

This practical work demonstrates how to fine-tune large language models (LLMs) using Parameter-Efficient Fine-Tuning (PEFT) techniques, specifically LoRA (Low-Rank Adaptation), on a medical dataset.

## Overview

This notebook provides a complete training pipeline for fine-tuning Llama 3.2 (or TinyLlama) on medical data using Hugging Face Transformers and the PEFT library. The project covers the entire workflow from model loading to evaluation and inference.

## Key Topics

- Fine-tuning large language models with LoRA
- Using PEFT for efficient parameter updates
- Training on medical domain data
- Model evaluation and inference
- Saving and loading fine-tuned models

## Technologies Used

- **Transformers (Hugging Face)**: Model loading and training utilities
- **PyTorch**: Deep learning framework
- **PEFT**: Parameter-Efficient Fine-Tuning library for LoRA
- **Datasets (Hugging Face)**: Medical dataset loading
- **Accelerate**: Training acceleration utilities
- **Hugging Face Hub**: Model and dataset management

## Structure

The notebook follows a complete training pipeline:

1. **Model Loading**: Load Llama 3.2 or TinyLlama model and tokenizer
2. **PEFT Configuration**: Set up LoRA configuration for efficient fine-tuning
3. **Data Preparation**: Load and preprocess medical dataset
4. **Training**: Fine-tune the model using the Trainer API
5. **Evaluation**: Assess model performance on test data
6. **Inference**: Test the fine-tuned model with sample queries
7. **Saving**: Save the adapter weights for later use

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Set up Hugging Face authentication (required for gated models like Llama):
```python
from huggingface_hub import login
login(token="your_token_here")
```

3. Launch Jupyter Notebook:
```bash
jupyter notebook
```

4. Open `finetune_llama_medical.ipynb`

## Usage

Run the cells sequentially. The notebook is configured to use:
- **MPS backend** for Apple Silicon Macs
- **CUDA** for NVIDIA GPUs (modify device configuration if needed)
- **TinyLlama** as a lightweight alternative (switch to Llama 3.2 once access is approved)

## Model Files

This directory contains:
- `llama3_medical_lora/`: Fine-tuned LoRA adapter weights
- `results/checkpoint-50/`: Training checkpoint with optimizer states
- `evaluation_results.json`: Model evaluation metrics

## Notes

- LoRA allows fine-tuning with significantly fewer parameters than full fine-tuning
- The notebook uses FP16 precision for memory efficiency
- For production use, ensure you have proper access to Llama models from Meta
- Medical datasets require careful handling and may have specific licensing requirements

