# GPT From Scratch: Character-Level Transformer

A lightweight, character-level decoder-only Transformer built from scratch using PyTorch. This project is based on the architecture described in Andrej Karpathy's "Let's build GPT" and is designed to demonstrate the core mechanics of modern Language Models.

## 🚀 Overview

This model trains on a custom dataset (`input.txt`) to learn the statistical patterns of characters and their sequences. Once trained, it can generate text in the style of the input data and includes an interactive chatbot mode for real-time testing.

## 🧠 Architecture

The model follows the standard GPT (Generative Pre-trained Transformer) architecture:
- **Character-Level Tokenization**: Processes individual characters as tokens.
- **Learned Embeddings**: Token and Positional embeddings are learned during training.
- **Transformer Blocks**: Multiple stacked blocks consisting of:
    - **Causal Multi-Head Self-Attention**: Allows tokens to attend to past positions while masking future ones.
    - **Position-wise Feed-Forward Networks**: Enhances the representation of each token independently.
    - **Layer Normalization (Pre-LN)**: Improves training stability and convergence.
- **Residual Connections**: Facilitates gradient flow through deep layers.

## 📊 Training Performance

The model shows strong convergence over 5,000 iterations. Below is a snapshot of the training process showing the reduction in cross-entropy loss:

![Training Results](training_results.png)

*The loss decreases significantly from ~3.55 to ~0.028, indicating that the model has successfully memorized and learned the patterns in the small input dataset.*

## 🛠️ Installation

Ensure you have Python 3.10+ and the required dependencies installed:

```bash
pip install -r requirements.txt
```

## 💻 Usage

1. **Prepare Data**: Place your training text in `input.txt`.
2. **Train & Chat**: Run the script to start training. After training, the script automatically enters an interactive mode.
   ```bash
   python gpt_from_scratch.py
   ```
3. **Interactive Mode**: Simply type a prompt at the terminal. The model will generate a response based on what it learned. Press Enter twice to exit.

## ⚙️ Hyperparameters

The model configuration can be adjusted in the script:
- `batch_size`: 32
- `block_size`: 128 (Context length)
- `n_embd`: 192 (Embedding dimension)
- `n_head`: 6
- `n_layer`: 4
- `learning_rate`: 3e-4

## 📜 Credits
This implementation is inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and the "Zero to Hero" series.
