# CussNet — A Character-Level Transformer Language Model (From Scratch)

## Overview

CussNet is a character-level Transformer-based language model implemented entirely from scratch using PyTorch.  
The primary objective of this project was to gain a deep, first-principles understanding of how modern language models work internally, including tokenization, attention mechanisms, model architecture, and training dynamics, without relying on high-level abstractions or external model libraries.

This project reflects hands-on experience with low-level deep learning implementation, Transformer internals, GPU-based training, and research-oriented model development.

---

## What the Model Does

CussNet learns to predict the next character in a sequence given a fixed-length context of previous characters.

In simple terms:
- A text file is provided as training data
- Each character is treated as an individual token
- The model learns statistical and semantic patterns between characters
- During inference, it can generate new text character by character

This is the same core learning objective used in GPT-style language models, implemented at the character level.

---

## Project Structure

```text
cussnet/
│
├── train_cussnet.py     # Training script
├── generate.py          # Text generation / inference script
├── cussnet.pt           # Trained model weights
├── tokenizer.json       # Saved character vocabulary
├── tweets.txt           # Training dataset
├── data.txt             # Optional raw text file
├── run_cussnet.pbs      # HPC job submission script
├── cussnetvenv/         # Python virtual environment
└── __pycache__/         # Python cache
````

---

## Tokenization Strategy

CussNet uses a character-level tokenizer implemented manually.

The tokenizer:

* Scans the entire dataset
* Extracts all unique characters
* Assigns each character a unique integer ID
* Provides encoding (text → integers) and decoding (integers → text)

Using character-level tokenization avoids out-of-vocabulary issues and keeps the preprocessing logic fully transparent, making it easier to understand how raw text is converted into model inputs.

The tokenizer is saved to disk so the same vocabulary can be reused during inference.

---

## Dataset Preparation

Training data is prepared using a sliding window approach.

For a fixed block size:

* The input sequence consists of `N` consecutive characters
* The target sequence is the same window shifted by one character

Example:

Input:

```
"hello"
```

Target:

```
"ello!"
```

This setup trains the model to learn the conditional probability of the next character given the previous context, which is the standard objective in autoregressive language modeling.

---

## Model Architecture

CussNet is a decoder-only Transformer model composed of stacked self-attention blocks.

### Embedding Layer

* Token embeddings convert character IDs into dense vectors
* Positional embeddings encode the position of each character in the sequence
* Both embeddings are summed and passed through dropout

This allows the model to distinguish between identical characters appearing at different positions.

---

### Transformer Block

Each block contains the following components:

#### Layer Normalization

Used before attention and feed-forward layers to stabilize training and improve gradient flow.

#### Causal Self-Attention

* Implements multi-head self-attention
* Uses a causal (lower-triangular) mask to prevent the model from attending to future tokens
* Computes scaled dot-product attention using Query, Key, and Value projections

This ensures that predictions at each time step only depend on past context.

#### Feed-Forward Network

A two-layer fully connected network with a GELU activation in between.

This component allows the model to learn non-linear transformations and richer representations after attention.

---

### Output Head

The final layer projects the Transformer output back to vocabulary size, producing logits for the next character prediction.

During training, cross-entropy loss is computed between the predicted logits and the target characters.

---

## Training Configuration

The model is trained with the following configuration:

* Number of Transformer layers: 6
* Attention heads per layer: 6
* Embedding dimension: 384
* Context length (block size): 256
* Batch size: 64
* Training epochs: 5
* Optimizer: AdamW
* Learning rate: 3e-4
* Dropout rate: 0.1

These values were selected to balance model capacity, training stability, and available compute resources.

---

## Training Process

During each epoch:

1. Batches are loaded using a PyTorch DataLoader
2. Inputs and targets are moved to GPU if available
3. Forward pass computes logits and loss
4. Backpropagation computes gradients
5. Optimizer updates model parameters
6. Validation loss is computed at the end of the epoch

This training loop follows standard practices used in production-grade deep learning systems.

---

## Loss Function

Cross-entropy loss is used to measure how well the predicted character distribution matches the true next character.

Each character in the vocabulary is treated as a separate class, making this a multi-class classification problem at every time step.

---

## Saving and Reuse

After training:

* Model weights are saved to `cussnet.pt`
* Tokenizer vocabulary is saved to `tokenizer.json`

This separation allows the trained model to be reused for inference or extended experimentation without retraining.

---

## Execution Environment

The code is designed to run on both CPU and GPU environments.
It automatically detects CUDA availability and supports execution on high-performance computing clusters using a PBS job script.
