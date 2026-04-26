# MARS: Multi-Agent Recommender System

A three-stage e-commerce recommendation pipeline combining semantic retrieval, 
user behavior modeling, and RL-based ranking with cold-start optimization.

## Results
- 19.1% mean regret reduction over Standard Thompson Sampling baseline
- 85% win rate across 200 seeds × 2,000 rounds (t=14.24, p<0.001, d=1.01)
- Surfaced 21.3% performance gap in cold-start scenarios invisible to offline metrics
- Selected for Research Innovation and Showcase

## Architecture
User Behavior Modeling → Semantic Retrieval → RL-based Ranking

1. **Retrieval**: FAISS ANN search with Sentence-BERT embeddings over 145K+ items
2. **Cold-start**: Thompson Sampling with semantic Beta prior initialized from 
   content similarity
3. **Evaluation**: Online simulation framework replacing flawed offline batch pipeline

## Dataset
Amazon Electronics (6.4M interactions, 507K+ used, 28.4% cold-start rate)

## Tech Stack
Python, PyTorch, FAISS, Sentence-BERT, NumPy, Thompson Sampling

## Key Innovation
Standard TS assigns uniform priors to new items, causing near-zero initial 
estimates. Our semantic prior initializes Beta distribution parameters using 
SBERT embedding similarity to warm items, enabling informed exploration from 
the first interaction.
