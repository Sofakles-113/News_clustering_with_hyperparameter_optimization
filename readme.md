## Overview

A production-ready pipeline for semantic clustering and topic modeling of news articles using BERTopic with hyperparameter optimization. The system goes beyond basic text similarity. It recognizes that certain words—like politician names, locations, and organizations—carry more weight in political discourse. It also considers when articles were published, since timing matters in news. All of this gets baked into how articles are compared and grouped. The pipeline first reads out the articles and pulls out named people, places, organizations. These get emphasized in the text representation. Then it generates embeddings using a transformer model, which turns text into numerical vectors that capture semantic meaning. Before clustering, the system runs an hyperparameter optimization phase. It tries different combinations of clustering parameters and measures which combination produces the best results. This uses Optuna, which is smart about exploring the parameter space efficiently. Once it finds good parameters, it runs BERTopic to discover topics and assign articles to them. The results—clusters, assignments, quality metrics—all get stored in PostgreSQL for later analysis. The clustering/models/config.py file controls most behavior. You can change which embedding model to use, how much weight to give to entities versus regular text, which entity types matter to you, and how aggressively the optimizer should search for better parameters.


## Quickstart

-> ./setup_venv.sh

-> createdb political_discourse

-> psql political_discourse -c "CREATE EXTENSION vector;

load articles into db

-> python3 main.py

## Example output

INFO:clustering_optuna_ner:Storing clustering results...
INFO:clustering_optuna_ner:Clustering results stored successfully
INFO:clustering_optuna_ner:Optimization pipeline completed successfully!
INFO:clustering_optuna_ner:Created 71 clusters

=== OPTIMIZATION RESULTS ===
Best score: 0.754
Best parameters: {'n_neighbors': 31, 'n_components': 4, 'min_dist': 0.1814719266862637, 'min_cluster_size': 3, 'min_samples': 1, 'ngram_max': 1, 'min_df': 5, 'max_df': 0.695007382957932, 'reduce_frequent_words': True, 'bm25_weighting': True, 'temporal_weight': 0.09429483908891298, 'top_n_words': 18, 'min_topic_size': 12}
Best metrics: {'silhouette': 0.17111842334270477, 'davies_bouldin': 1.581739047132624, 'calinski_harabasz': 7.590999487216646, 'n_topics': 71, 'n_outliers': 68, 'outlier_ratio': 0.13934426229508196, 'avg_topic_size': 5.915492957746479, 'std_topic_size': 5.502231247471758, 'avg_confidence': 0.6502253743466359, 'min_confidence': 0.008526256395475542}

=== CLUSTERING SUMMARY ===
Total clusters: 71

Top clusters:
  topic_0: 0_brandenburgische_cdu landeschef_brandenburg spd_koalition spd
    Articles: 38, Avg similarity: 0.754
    Description: Keywords: brandenburgische, cdu landeschef, brandenburg spd, koalition spd, bundesvorsitzende, sozialdemokraten, landesvorsitzende, brandenburgs woidke, fest, abgestimmt

  topic_1: 9_geplanten reform_koalitionsausschuss_koalitionsausschuss cdu_diskussion
    Articles: 9, Avg similarity: 0.741
    Description: Keywords: geplanten reform, koalitionsausschuss, koalitionsausschuss cdu, diskussion, bundestag merz, unionsfraktion, abstimmung, kompromiss, union merz, merz bundestag

  topic_2: 2_deutschland bundestag_bundestag spd_merz bundestag_bundestag merz
    Articles: 21, Avg similarity: 0.512
    Description: Keywords: deutschland bundestag, bundestag spd, merz bundestag, bundestag merz, bayerischen, spd bundestag, rundfunk, merz deutschland, cdu politikerin, unionsfraktion

....
