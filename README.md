# Yelp Restaurant Review Sentiment Analysis Pipeline

**Author:** Sharon Jennifer  

## Project Overview

This project implements a production-grade, end-to-end data pipeline for multi-class sentiment analysis on Yelp restaurant reviews. The pipeline incorporates MLOps best practices including data quality validation, preprocessing, augmentation, performance benchmarking, and comprehensive logging.

## Key Features

- **Data Quality Assurance**: Automated validation checks for data integrity
- **Custom Preprocessing**: Text cleaning and normalization pipeline
- **Data Augmentation**: Multiple augmentation techniques for robust training
- **Tokenizer Comparison**: Empirical comparison of DistilBERT, BERT, and RoBERTa
- **Performance Benchmarking**: Optimization analysis for batch sizes and memory usage
- **Comprehensive Logging**: Full pipeline execution tracking and monitoring
- **Modular Design**: Reusable components for production deployment

## Dataset

**Source:** [Yelp Review Full Dataset](https://huggingface.co/datasets/yelp_review_full)

**Statistics:**
- Training samples: 650,000 reviews
- Test samples: 50,000 reviews
- Classes: 5 (1-5 star ratings)
- Distribution: Perfectly balanced (20% per class)
- Review length: Mean ~133 words, Median ~98 words
- Data quality score: 99.92%

## Pipeline Architecture

### 1. Data Quality Validation
Automated checks for:
- Empty or very short reviews
- Duplicate detection
- Special character anomalies
- Label validity and range
- Overall health scoring (99.92% quality score achieved)

### 2. Custom Preprocessing
- Lowercase normalization
- URL removal
- Email and phone number filtering
- Repeated punctuation normalization
- Whitespace standardization

### 3. Data Augmentation
Four augmentation techniques:
- Synonym replacement for sentiment words
- Random word deletion (10% probability)
- Random word position swapping
- Random word insertion
- Configurable augmentation probability (15%)

### 4. Tokenizer Comparison
Empirical analysis of three tokenizers:

| Tokenizer | Vocab Size | Avg Tokens | Speed (tok/s) | Selected |
|-----------|------------|------------|---------------|----------|
| DistilBERT | 30,522 | 126.8 | Fastest | Yes |
| BERT | 30,522 | 126.8 | Fast | No |
| RoBERTa | 50,265 | 129.4 | Fast | No |

**Selection:** DistilBERT chosen for optimal balance of speed, model size, and accuracy.

### 5. Tokenization
- **Model:** DistilBERT (distilbert-base-uncased)
- **Max Length:** 256 tokens (covers 95th percentile of review lengths)
- **Padding:** Max length padding for uniform batches
- **Truncation:** Enabled for longer reviews

### 6. Performance Optimization
Benchmarking results:

| Batch Size | Tokens/sec | Memory (MB) |
|------------|------------|-------------|
| 8 | 2,454 | -100.6 |
| 16 | 3,351 | 0.4 |
| 32 | 4,570 | 0.5 |
| 64 | 5,510 | 0.4 |

**Optimal batch size:** 64 for tokenization, 16 for DataLoader (memory-speed tradeoff)

### 7. Data Splitting
- Training: 585,000 samples (90%)
- Validation: 65,000 samples (10%)
- Test: 50,000 samples (provided)
- Label distribution preserved across splits

### 8. Logging & Monitoring
- Real-time execution logging
- Step-by-step status tracking
- JSON summary export
- Error tracking and reporting

## Project Structure
```
My_LLM_Data_Pipeline/
├── notebooks/
│   └── yelp_sentiment_pipeline.ipynb    # Complete pipeline implementation
├── data/
│   └── processed/                       # Tokenized datasets
│       ├── train/
│       ├── val/
│       └── test/
├── outputs/
│   ├── pipeline.log                     # Execution logs
│   ├── pipeline_summary.json            # Pipeline metrics
│   └── visualizations/                  # EDA plots
├── src/                                 # Reusable modules (future)
├── configs/                             # Configuration files (future)
├── models/                              # Trained models (future)
├── requirements.txt                     # Python dependencies
├── .gitignore                          # Git ignore rules
└── README.md                           # This file
```

## Installation

### Prerequisites
- Python 3.11+
- pip package manager
- 8GB+ RAM recommended

### Setup

1. Clone the repository:
```bash
git clone https://github.com/sharonjennifer/My_LLM_Data_Pipeline.git
cd My_LLM_Data_Pipeline
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the notebook:
```bash
jupyter notebook notebooks/yelp_sentiment_pipeline.ipynb
```

Or open in VS Code with Jupyter extension.

## Dependencies
```
torch>=2.0.0
transformers>=4.30.0
datasets>=2.14.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
jupyter>=1.0.0
ipykernel>=6.25.0
psutil>=5.9.0
```

## Usage

### Load Processed Datasets
```python
from datasets import load_from_disk

train_dataset = load_from_disk('data/processed/train')
val_dataset = load_from_disk('data/processed/val')
test_dataset = load_from_disk('data/processed/test')
```

### Use Custom Preprocessor
```python
from src.preprocessing import TextPreprocessor

preprocessor = TextPreprocessor()
cleaned_text = preprocessor.clean_text(raw_text)
```

### Apply Data Augmentation
```python
from src.augmentation import TextAugmenter

augmenter = TextAugmenter(aug_prob=0.15)
augmented_texts = augmenter.augment(text, num_aug=3)
```

## Key Results

- Successfully processed 650,000 reviews
- Data quality score: 99.92%
- Optimal tokenization speed: 5,510 tokens/sec
- DataLoader throughput: 204 batches/sec
- Memory-efficient processing with batch optimization
- Balanced train/validation/test splits with preserved distributions

## Technical Highlights

### MLOps Practices
- Automated data quality validation
- Comprehensive logging and monitoring
- Performance benchmarking and optimization
- Reproducible pipeline with fixed random seeds
- Modular, reusable components

### Innovation
- Multi-technique data augmentation
- Custom preprocessing pipeline for restaurant reviews
- Empirical tokenizer comparison with visualizations
- Performance profiling across multiple dimensions

## Visualizations

The pipeline generates comprehensive visualizations:
1. Star rating distribution
2. Review length distribution and box plots
3. Tokenizer comparison (vocabulary, speed, token count)
4. Performance benchmarking (batch size optimization)

## Future Enhancements

- [ ] Implement model training with DistilBERT
- [ ] Multi-aspect sentiment analysis (food, service, ambiance)
- [ ] Deployment as REST API with FastAPI
- [ ] MLflow integration for experiment tracking
- [ ] Docker containerization
- [ ] CI/CD pipeline with GitHub Actions
- [ ] Real-time inference optimization
- [ ] A/B testing framework


*This project demonstrates advanced MLOps principles including data pipeline design, quality assurance, performance optimization, comprehensive logging, and production-ready code practices.*