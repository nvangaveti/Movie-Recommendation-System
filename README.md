# 🎬 Personalized Movie Recommendation System

A machine learning project that builds and compares multiple recommendation approaches on the MovieLens 100K dataset, including collaborative filtering, SVD matrix factorization, content-based filtering, and a hybrid model.

---

## 📌 Project Overview

Recommendation systems are at the core of platforms like Netflix, Spotify, and Amazon. This project simulates a real-world personalization pipeline by implementing and evaluating three recommendation approaches and combining them into a hybrid model.

**Dataset:** [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) — 100,000 ratings from 943 users across 1,682 movies.

---

## 🧠 Approaches Implemented

| Model | Description |
|-------|-------------|
| User-Based Collaborative Filtering | Finds similar users via cosine similarity and predicts ratings based on their preferences |
| SVD Matrix Factorization | Decomposes the user-item matrix into latent factors to handle sparsity |
| Content-Based Filtering | Uses TF-IDF on movie genres to find similar movies |
| Hybrid Model | Combines SVD score and content similarity with a weighted alpha parameter |

---

## 📊 Results

| Model | Mean RMSE | Mean MAE |
|-------|-----------|----------|
| User-Based CF | 0.9781 | 0.7726 |
| SVD Matrix Factorization | 0.9355 | 0.7378 |

- **SVD outperforms User-Based CF by 4.4% on RMSE**
- Evaluated using 5-fold cross-validation
- Matrix sparsity: 93.7% — highlights why latent factor models outperform memory-based approaches

---

## 📁 Project Structure

```
movie-recommendation-system/
│
├── ml-100k/                  # MovieLens 100K dataset
│   ├── u.data                # 100K ratings
│   ├── u.item                # Movie info + genres
│   └── u.user                # User demographics
│
├── notebook.ipynb            # Main project notebook
├── model_comparison.png      # RMSE/MAE comparison chart
└── README.md
```

---

## 🔧 Tech Stack

- **Python** — Pandas, NumPy, Matplotlib, Seaborn
- **Scikit-learn** — TF-IDF, Cosine Similarity
- **Scikit-Surprise** — SVD, KNNBasic, cross-validation
- **Jupyter / Google Colab**

---

## 🚀 How to Run

1. Clone the repository:
```bash
git clone https://github.com/nvangaveti/movie-recommendation-system.git
cd movie-recommendation-system
```

2. Install dependencies:
```bash
pip install pandas numpy scikit-learn scikit-surprise matplotlib seaborn
```

3. Download the dataset from [grouplens.org](https://grouplens.org/datasets/movielens/100k/) and place it in the `ml-100k/` folder.

4. Open and run `notebook.ipynb` in Jupyter or Google Colab.

---

## 📈 Key Findings

- The user-item matrix has **93.7% sparsity** — only 6.3% of all possible ratings exist, making memory-based methods less reliable.
- **SVD** handles sparsity better by learning latent user and movie factors, achieving a mean RMSE of **0.9355** across 5 folds.
- **Content-based filtering** using TF-IDF on genre features enables movie-to-movie similarity without requiring user history.
- The **hybrid model** combines SVD predicted ratings with content similarity scores (weighted by alpha=0.7), simulating real-world personalization pipelines.

---

## 👤 Author

**Nikhil Vangaveti**
- GitHub: [@nvangaveti](https://github.com/nvangaveti)
- LinkedIn: [linkedin.com/in/nvangaveti](https://linkedin.com/in/nvangaveti)
- Email: vangavetinikhil@gmail.com
