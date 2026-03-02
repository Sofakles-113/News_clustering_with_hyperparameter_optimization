import psycopg2
import logging
import json
from typing import List, Dict, Any
import numpy as np
from clustering.storage.base import StorageBackend
from clustering.models.schemas import Article, Cluster, ArticleCluster, OptimizationResult
from clustering.core.utils import NumpyEncoder, safe_similarity_score

logger = logging.getLogger(__name__)

class PostgresStorage(StorageBackend):
    """PostgreSQL implementation of storage backend"""

    def __init__(self, config):
        self.config = config
        self.conn = None

    def connect(self) -> None:
        """Establish PostgreSQL connection"""
        try:
            self.conn = psycopg2.connect(
                host=self.config.host,
                database=self.config.database,
                user=self.config.user,
                password=self.config.password,
                port=self.config.port
            )
            self.conn.autocommit = False
            logger.info("Connected to PostgreSQL")
        except Exception as e:
            logger.error(f"PostgreSQL connection failed: {e}")
            raise

    def disconnect(self) -> None:
        """Close PostgreSQL connection"""
        if self.conn:
            self.conn.close()
            logger.info("Disconnected from PostgreSQL")

    def setup_tables(self, embedding_dimension: int) -> None:
        """Create PostgreSQL tables"""
        create_sql = f"""
        CREATE EXTENSION IF NOT EXISTS vector;

        CREATE TABLE IF NOT EXISTS articles (
            article_id TEXT PRIMARY KEY,
            headline TEXT NOT NULL,
            content TEXT NOT NULL,
            published_date TIMESTAMP,
            scraped_at TIMESTAMP,
            source TEXT,
            processing_status TEXT DEFAULT 'raw',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS article_embeddings (
            article_id TEXT PRIMARY KEY,
            embedding vector({embedding_dimension}),
            model_name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (article_id) REFERENCES articles(article_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS semantic_clusters (
            cluster_id TEXT PRIMARY KEY,
            cluster_name TEXT,
            cluster_description TEXT,
            cluster_type TEXT DEFAULT 'semantic',
            num_articles INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            clustering_params JSONB
        );

        CREATE TABLE IF NOT EXISTS article_clusters (
            id SERIAL PRIMARY KEY,
            article_id TEXT,
            cluster_id TEXT,
            similarity_score DOUBLE PRECISION CHECK (similarity_score >= 0.0 AND similarity_score <= 1.0),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (article_id) REFERENCES articles(article_id) ON DELETE CASCADE,
            FOREIGN KEY (cluster_id) REFERENCES semantic_clusters(cluster_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS optimization_results (
            id SERIAL PRIMARY KEY,
            study_name TEXT NOT NULL,
            best_params JSONB NOT NULL,
            best_score DOUBLE PRECISION NOT NULL,
            best_metrics JSONB,
            n_trials INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_article_clusters_article ON article_clusters(article_id);
        CREATE INDEX IF NOT EXISTS idx_article_clusters_cluster ON article_clusters(cluster_id);
        """

        try:
            with self.conn.cursor() as cursor:
                cursor.execute(create_sql)
            self.conn.commit()
            logger.info("Tables created successfully")
        except Exception as e:
            logger.error(f"Table creation failed: {e}")
            self.conn.rollback()
            raise

    def store_articles(self, articles: List[Article]) -> None:
        """Store articles in PostgreSQL"""
        insert_sql = """
        INSERT INTO articles (article_id, headline, content, published_date, scraped_at, source, processing_status)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (article_id) DO NOTHING
        """

        try:
            with self.conn.cursor() as cursor:
                for article in articles:
                    cursor.execute(insert_sql, (
                        article.article_id,
                        article.headline,
                        article.content,
                        article.published_date,
                        article.scraped_at,
                        article.source,
                        article.processing_status
                    ))
            self.conn.commit()
            logger.info(f"Stored {len(articles)} articles")
        except Exception as e:
            logger.error(f"Article storage failed: {e}")
            self.conn.rollback()
            raise

    def store_embeddings(self, embeddings: Dict[str, np.ndarray], model_name: str) -> None:
        """Store embeddings in PostgreSQL"""
        insert_sql = """
        INSERT INTO article_embeddings (article_id, embedding, model_name)
        VALUES (%s, %s, %s)
        ON CONFLICT (article_id) DO UPDATE SET embedding = EXCLUDED.embedding
        """

        try:
            with self.conn.cursor() as cursor:
                for article_id, embedding in embeddings.items():
                    cursor.execute(insert_sql, (
                        article_id,
                        embedding.tolist(),
                        model_name
                    ))
            self.conn.commit()
            logger.info(f"Stored {len(embeddings)} embeddings")
        except Exception as e:
            logger.error(f"Embedding storage failed: {e}")
            self.conn.rollback()
            raise

    def store_clusters(self, clusters: List[Cluster]) -> None:
        """Store clusters in PostgreSQL"""
        insert_sql = """
        INSERT INTO semantic_clusters (cluster_id, cluster_name, cluster_description, num_articles, clustering_params)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (cluster_id) DO UPDATE SET cluster_name = EXCLUDED.cluster_name
        """

        try:
            with self.conn.cursor() as cursor:
                for cluster in clusters:
                    cursor.execute(insert_sql, (
                        cluster.cluster_id,
                        cluster.cluster_name,
                        cluster.cluster_description,
                        cluster.num_articles,
                        json.dumps(cluster.clustering_params, cls=NumpyEncoder)
                    ))
            self.conn.commit()
            logger.info(f"Stored {len(clusters)} clusters")
        except Exception as e:
            logger.error(f"Cluster storage failed: {e}")
            self.conn.rollback()
            raise

    def store_article_clusters(self, article_clusters: List[ArticleCluster]) -> None:
        """Store article-cluster relationships"""
        insert_sql = """
        INSERT INTO article_clusters (article_id, cluster_id, similarity_score)
        VALUES (%s, %s, %s)
        ON CONFLICT DO NOTHING
        """

        try:
            with self.conn.cursor() as cursor:
                for ac in article_clusters:
                    safe_score = safe_similarity_score(ac.similarity_score)
                    cursor.execute(insert_sql, (
                        ac.article_id,
                        ac.cluster_id,
                        safe_score
                    ))
            self.conn.commit()
            logger.info(f"Stored {len(article_clusters)} article-cluster relationships")
        except Exception as e:
            logger.error(f"Article-cluster storage failed: {e}")
            self.conn.rollback()
            raise

    def store_optimization_results(self, results: OptimizationResult) -> None:
        """Store optimization results"""
        insert_sql = """
        INSERT INTO optimization_results (study_name, best_params, best_score, best_metrics, n_trials)
        VALUES (%s, %s, %s, %s, %s)
        """

        try:
            with self.conn.cursor() as cursor:
                cursor.execute(insert_sql, (
                    results.study_name,
                    json.dumps(results.best_params, cls=NumpyEncoder),
                    float(results.best_score),
                    json.dumps(results.best_metrics, cls=NumpyEncoder),
                    results.n_trials
                ))
            self.conn.commit()
            logger.info(f"Stored optimization results for {results.study_name}")
        except Exception as e:
            logger.error(f"Optimization storage failed: {e}")
            self.conn.rollback()
            raise

    def get_clustering_summary(self) -> Dict[str, Any]:
        """Get clustering summary"""
        query = """
        SELECT
            sc.cluster_id,
            sc.cluster_name,
            COUNT(ac.article_id) as num_articles,
            AVG(ac.similarity_score) as avg_similarity
        FROM semantic_clusters sc
        LEFT JOIN article_clusters ac ON sc.cluster_id = ac.cluster_id
        GROUP BY sc.cluster_id, sc.cluster_name
        ORDER BY num_articles DESC
        """

        try:
            with self.conn.cursor() as cursor:
                cursor.execute(query)
                results = cursor.fetchall()

            return {
                'total_clusters': len(results),
                'clusters': [
                    {
                        'cluster_id': r[0],
                        'cluster_name': r[1],
                        'num_articles': r[2],
                        'avg_similarity': float(r[3]) if r[3] else 0.0
                    }
                    for r in results
                ]
            }
        except Exception as e:
            logger.error(f"Summary retrieval failed: {e}")
            return {'total_clusters': 0, 'clusters': []}
