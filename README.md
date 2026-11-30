# vehicle-damage-assessment
Deep learning project that detects car damage from images and estimates repair cost for insurance claims.
# Travel Itinerary Recommender using Deep Q-Learning (HyCAR-DQN)

A hybrid recommender with a Deep Q-Network (DQN) planner that builds multi-day tourism itineraries.

## Problem
Tourists must choose places within a limited budget and time. This project recommends places and plans a day-by-day itinerary under those limits.

## Dataset
Indonesian tourism data (437 places) from four CSV files: places, user ratings, users and tour packages.

## What I did
1. Ran extensive EDA (about 40 charts) on places, ratings, users and packages.
2. Built a planning environment with real prices, visit durations and travel time from coordinates (budget, 8 hours per day, 3 days x 3 stops).
3. Trained a DQN agent with action masking and compared it with random, greedy and LinUCB baselines.
4. Built a hybrid recommender mixing collaborative, content and popularity signals, with a novelty bonus.
5. Built a place-category classifier from text and city features.

## Results
- Category classifier: 80.9% cross-validated accuracy (macro-F1 0.85).
- All planners were compared on the same user contexts.

## Limitations
User ratings in this dataset are close to random (rating prediction ROC-AUC about 0.50), so personalised ranking did not beat simple baselines.

## Tools
Python, PyTorch, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn
