# Machine Learning - From Raw Emails to Relationship Graphs

This project analyzes the Enron email dataset using NLP, LLMs, ML, DL, and GNNs to classify emails as work-related or not, extract features, cluster topics, and build relationship graphs.

## Project Structure

- **0. Machine Learning - Limpieza de Datos.ipynb**  
  Data cleaning: removes quoted text, signatures, disclaimers, and normalizes email bodies and subjects. Generates features like `is_reply`, `is_forward`, and creates a `classifier_text` field.

- **1. Machine Learning - Feature Engineering.ipynb**  
  Feature engineering: extracts linguistic and semantic features (e.g., `has_verbs`, `has_question`, `word_count`, time features). Saves enriched data for modeling.

- **2. Machine Learning - Crear Embeddings.ipynb**  
  Generates sentence embeddings for each email using `sentence-transformers` and saves them for clustering and downstream tasks.

- **3. Machine Learning - Clustering.ipynb**  
  Clusters emails using KMeans on embeddings. Extracts top words per cluster for topic labeling. Saves cluster assignments.

- **4. Machine Learning - Sampleo para Clasificación OpenIA.ipynb**  
  Stratified sampling of emails for manual or LLM-based labeling (OpenAI). Prepares balanced samples by text length.

- **5. Machine Learning - Clasificación Real de Correos.ipynb**  
  (Empty/placeholder for real email classification results.)

- **6. Machine Learning - Modelo Laboral vs No Laboral.ipynb**  
  Trains and evaluates ML models (Logistic Regression, XGBoost, Neural Networks) to classify emails as work-related or not, using embeddings and engineered features. Compares with LLM and zero-shot models.

- **7. Machine Learning - Analisis Exploratorio de Datos.ipynb**  
  Exploratory data analysis: visualizes distributions, time trends, sender/receiver stats, and cluster summaries.

- **8. Machine Learning - GNN v1.ipynb**  
  Prepares data for Graph Neural Networks (GNNs), builds a PyTorch Geometric pipeline for link prediction (work vs non-work relationships), and analyzes results.

- **8. Machine Learning - GNN.ipynb**  
  (Alternate/extended GNN analysis notebook.)

- **9. Machine Learning - Analisis de Grafo.ipynb**  
  Builds and analyzes the email relationship graph using NetworkX and Louvain community detection. Visualizes communities, node roles, and relationship types.

- **db/classified_emails_openai_gpt-3.5-turbo.csv**  
  CSV with email IDs, text, and LLM-based work-related labels.


## Data Flow

1. **Raw emails** → Cleaned and structured (`0. Limpieza de Datos`)
2. **Feature extraction** (`1. Feature Engineering`)
3. **Embeddings** (`2. Crear Embeddings`)
4. **Clustering** (`3. Clustering`)
5. **Labeling** (manual/LLM, `4. Sampleo...` and `db/classified_emails_openai_gpt-3.5-turbo.csv`)
6. **Model training** (`6. Modelo Laboral vs No Laboral`)
7. **EDA and visualization** (`7. Analisis Exploratorio de Datos`)
8. **Graph/network analysis** (`8. GNN`, `9. Analisis de Grafo`)

## Main Technologies

- Python (pandas, numpy, scikit-learn, matplotlib, seaborn, networkx, torch, torch-geometric)
- Sentence Transformers for embeddings
- Community detection (Louvain)
- ML/DL models: Logistic Regression, XGBoost, Neural Networks, GNNs
- LLM-based labeling (OpenAI GPT-3.5-turbo)

---

For details, see each notebook and the code comments.

--

Credits
Developed by Nicolás Ramírez - Ney Pellerano - Emilio Ramirez - Pedro Pacheco
Universidad de Navarra
Master in Big Data Science & AI

All rights reserved No reuse or redistribution is permitted without explicit consent from the author.

License
All rights reserved.

This repository is shared for academic and informational purposes only.
No reuse, reproduction, or redistribution of the content is permitted without explicit written consent from the author.