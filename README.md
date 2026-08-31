# Stock News Sentiment Analysis

Sentiment analysis system that classifies stock news as positive, neutral, or negative using Word2Vec and Sentence Transformer embeddings with Random Forest and Neural Network classifiers.

## Dataset
349 daily news articles for a NASDAQ-listed company with corresponding Open/High/Low/Close price, Volume, and sentiment `Label` (1 = positive, 0 = neutral, -1 = negative).

## Approach
- EDA on news sentiment, price trends, and news length
- Embeddings: Word2Vec, Sentence Transformer (`BAAI/bge-base-en-v1.5`), Sentence Transformer (`all-MiniLM-L6-v2`)
- Classifiers: Random Forest, Neural Network (6 model combinations)

## Best Model
`all-MiniLM-L6-v2` embeddings + Neural Network — **58.6% test accuracy**, **0.577 F1-score**

## Tech Stack
Python, pandas, numpy, scikit-learn, gensim, sentence-transformers, PyTorch

## Run
```bash
pip install numpy==1.26.4 scikit-learn==1.6.1 scipy==1.13.1 gensim==4.3.3 sentence-transformers==3.4.1 pandas==2.2.2
```
Open `Stock_News_Sentiment_Analysis.ipynb` and run all cells (update the dataset path if not using Colab).
