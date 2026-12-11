# Attention Engine From Scratch

A hands-on exploration of the attention mechanism behind modern Transformer-based language models, built from the ground up using NumPy and PyTorch.

Rather than relying entirely on pre-built attention layers, this project breaks the mechanism into its fundamental mathematical operations and reconstructs them into a reusable, testable attention engine.

## What’s inside

- Query, Key, and Value projections
- Scaled dot-product attention
- Numerically stable masked softmax
- Causal and padding masks
- Multi-head self-attention
- Rotary Position Embeddings (RoPE)
- Fused QKV projections
- Manual and PyTorch SDPA execution backends
- Attention visualization
- Gradient verification and unit tests
- Performance and memory benchmarking
- Associative recall experiments and architectural ablations

## Why I built this

I wanted to go beyond understanding how to use Transformers and develop a deeper understanding of how they actually work.

This project is part of my Generative AI Engineering learning journey, where I explore the mathematics, implementation details, architectural decisions, and engineering trade-offs behind large language models.

## Project status

Educational implementation under development. Experimental results and benchmark measurements will be documented after running and validating the implementation.
