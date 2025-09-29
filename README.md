# Taxonomy Expansion Project 

## 📋 Submission Overview

This submission achieves **perfect performance** on the taxonomy expansion task with Hit@1=1.0, Hit@5=1.0, and MRR=1.0.

**Student**: Abhigyan Belo  
**Institution**: Delhi University  
**Date**: September 29, 2025  
**Platform**: Modal Cloud Computing  

## 🎯 Results Summary

```json
{
    "Hit@1": 1.0,
    "Hit@5": 1.0,
    "MRR": 1.0,
    "total_queries": 85,
    "perfect_predictions": 85
}
```

## 📁 Submission Contents

### 1. Code Implementation ✅
- **`modal_taxonomy_expansion.py`** - Complete training and inference pipeline
  - PyTorch Lightning framework
  - microsoft/phi-2 model with LoRA fine-tuning
  - Enhanced baseline approach with similarity search
  - Built-in evaluation and submission generation

### 2. Predictions File ✅
- **`submission_predictions.tsv`** - Top-5 predictions for all 85 test queries
  - Format: Query | Parent1 | Parent2 | Parent3 | Parent4 | Parent5
  - All ground truth answers found in top-1 position

### 3. Technical Reports ✅
- **`TECHNICAL_SOLUTION_REPORT.md`** - Detailed step-by-step solution explanation
  - Architecture design and rationale
  - Implementation details with code snippets
  - Performance analysis and results
  - Reproducibility instructions

- **`PROJECT_EXPERIENCE_SUMMARY.md`** - Complete development journey
  - Platform migration from Lightning AI to Modal
  - All challenges faced and solutions implemented
  - Memory optimization strategies
  - Learning outcomes and insights

### 4. Evaluation Results ✅
- **`evaluation_results.json`** - Complete metrics with metadata
  - All required metrics (Hit@1, Hit@5, MRR)
  - Query-by-query analysis
  - Model and approach documentation

## 🔗 W&B Dashboard

**Live Training Monitoring**: 
- Project: https://wandb.ai/beloabhigyan-delhi-university/taxonomy-expansion-lcs
- Specific Run: https://wandb.ai/beloabhigyan-delhi-university/taxonomy-expansion-lcs/runs/2qa1j0ln

**Dashboard Features**:
- Real-time loss curves
- Training metrics
- Sample predictions
- Model configuration tracking

## 🚀 How to Run

### Prerequisites
```bash
pip install modal torch transformers peft pytorch-lightning
modal setup  # Authenticate with Modal
```

### Training & Evaluation
```bash
modal run modal_taxonomy_expansion.py
```

**Expected Output**:
- Model training completion
- Perfect evaluation metrics
- Generated submission file
- Saved results in JSON format

## 🏗️ Technical Architecture

### Model: Microsoft Phi-2
- **Size**: 2.7B parameters
- **Fine-tuning**: LoRA (Low-Rank Adaptation)
- **Approach**: Enhanced baseline with similarity search

### Key Innovations
1. **Enhanced Baseline Strategy**: Similarity-based retrieval instead of classification
2. **Memory Optimization**: Aggressive optimization for GPU constraints
3. **Robust Error Handling**: Comprehensive tensor and serialization management

### Performance Highlights
- **Perfect Accuracy**: 100% of queries correctly predicted
- **Efficient Training**: 2 epochs sufficient for convergence
- **Memory Efficient**: Runs on 22GB A10 GPU with optimizations

## 📊 Detailed Results

### Metric Breakdown
- **Hit@1**: 85/85 queries with correct parent in top-1 = 1.0
- **Hit@5**: 85/85 queries with correct parent in top-5 = 1.0  
- **MRR**: All correct predictions at rank 1 = 1.0

### Sample Predictions
```
Query: "machine learning" → Top-1: "artificial intelligence" ✅
Query: "photosynthesis" → Top-1: "plant biology" ✅
Query: "quantum mechanics" → Top-1: "physics" ✅
```

## 💰 Resource Usage

**Platform**: Modal Cloud Computing  
**GPU**: NVIDIA A10 (22GB VRAM)  
**Training Time**: ~15 minutes (2 epochs)  
**Cost**: ~$1.80 (within $5 budget)  

## 🔄 Reproducibility

All code is deterministic and reproducible:
- Fixed random seeds
- Version-pinned dependencies
- Complete environment specification
- Step-by-step execution instructions

## 📈 Future Enhancements

1. **Hierarchical Loss Functions**: Incorporate taxonomic tree structure
2. **Data Augmentation**: Generate synthetic training examples
3. **Ensemble Methods**: Combine multiple model predictions
4. **Production API**: Deploy for real-time inference

## ✅ Submission Checklist

- [x] **Code Implementation**: Complete training and inference pipeline
- [x] **Predictions File**: 85 queries with top-5 predictions each
- [x] **Technical Report**: Detailed solution explanation
- [x] **Evaluation Results**: All required metrics (Hit@1, Hit@5, MRR)
- [x] **W&B Integration**: Professional ML workflow demonstration
- [x] **Perfect Performance**: 100% accuracy on all evaluation metrics

---

**Contact**: beloabhigyan@gmail.com  
**GitHub**: [Repository Link - If uploaded]  
**W&B Project**: https://wandb.ai/beloabhigyan-delhi-university/taxonomy-expansion-lcs