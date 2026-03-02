A production-ready pipeline for semantic clustering and topic modeling of news articles using BERTopic with hyperparameter optimization. The system goes beyond basic text similarity. It recognizes that certain words—like politician names, locations, and organizations—carry more weight in political discourse. It also considers when articles were published, since timing matters in news. All of this gets baked into how articles are compared and grouped. The pipeline first reads out the articles and pulls out named people, places, organizations. These get emphasized in the text representation. Then it generates embeddings using a transformer model, which turns text into numerical vectors that capture semantic meaning. Before clustering, the system runs an hyperparameter optimization phase. It tries different combinations of clustering parameters and measures which combination produces the best results. This uses Optuna, which is smart about exploring the parameter space efficiently. Once it finds good parameters, it runs BERTopic to discover topics and assign articles to them. The results—clusters, assignments, quality metrics—all get stored in PostgreSQL for later analysis.                                                                                                                                                                                        

quickstart

./setup_venv.sh
                                                                                                                                                                                                                                                                                                                                                         
createdb political_discourse

psql political_discourse -c "CREATE EXTENSION vector;

<load articles into db>

python3 main.py