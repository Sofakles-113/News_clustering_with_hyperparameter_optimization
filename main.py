from clustering_optuna_ner import NewsClusteringPipeline
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Main execution function - runs full clustering pipeline with optimization"""
    
    # Configuration
    SQLITE_FILE_PATH = "data/news_articles.db"
    POSTGRES_CONFIG = {
        'host': 'localhost',
        'database': 'political_discourse',
        'user': 'postgres',
        'password': 'your_password',
        'port': '5432'
    }
    
    pipeline = NewsClusteringPipeline(
        postgres_config=POSTGRES_CONFIG,
        embedding_model="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        use_llm=False,
        ollama_url="http://localhost:11434/v1",
        ollama_model="gemma2:2b",
        use_entity_extraction=True,  
        spacy_model="de_core_news_md",
        entity_labels=['PER', 'LOC', 'ORG', 'GPE']
    )
    
    print("\n=== RUNNING OPTIMIZATION MODE WITH ENTITY EXTRACTION ===")
    try:
        results = pipeline.run_optimization_pipeline(
            file_path=SQLITE_FILE_PATH,
            limit=500,
            n_trials=30,
            timeout=1800
        )
        
        if results:
            print("\n=== OPTIMIZATION RESULTS ===")
            print(f"Best score: {results['optimization']['best_score']:.4f}")
            print(f"Best parameters: {results['optimization']['best_params']}")
            print(f"Best metrics: {results['optimization']['best_metrics']}")
            
            print("\n=== CLUSTERING SUMMARY ===")
            print(f"Total clusters: {results['clustering']['total_clusters']}")
            print("\nTop clusters:")
            for cluster in results['clustering']['clusters'][:10]:
                print(f"  {cluster['cluster_id']}: {cluster['cluster_name']}")
                print(f"    Articles: {cluster['num_articles']}, Avg similarity: {cluster['avg_similarity']:.3f}")
                print(f"    Description: {cluster['cluster_description']}")
                print()
    
    except FileNotFoundError:
        print("\n=== RUNNING CLUSTERING MODE (NO OPTIMIZATION) ===")
        print(f"SQLite file not found at {SQLITE_FILE_PATH}")
        print("Skipping optimization pipeline. Running clustering with default parameters...")
        
        try:
            results = pipeline.run_clustering_pipeline(
                file_path=SQLITE_FILE_PATH,
                limit=500
            )
            
            if results:
                print("\n=== CLUSTERING SUMMARY ===")
                print(f"Total clusters: {results['total_clusters']}")
                print("\nTop clusters:")
                for cluster in results['clusters'][:10]:
                    print(f"  {cluster['cluster_id']}: {cluster['cluster_name']}")
                    print(f"    Articles: {cluster['num_articles']}, Avg similarity: {cluster['avg_similarity']:.3f}")
                    print()
        
        except Exception as e:
            logger.error(f"Clustering pipeline failed: {e}")
            raise
    
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        raise


if __name__ == "__main__":
    main()
