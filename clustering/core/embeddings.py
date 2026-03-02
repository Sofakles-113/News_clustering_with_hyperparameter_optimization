import logging
from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer
from datetime import datetime
from clustering.models.schemas import Article
from clustering.models.config import EmbeddingConfig

logger = logging.getLogger(__name__)


def add_temporal_features(embeddings: np.ndarray, dates: List[datetime], temporal_weight: float = 0.1) -> np.ndarray:
    """
    Augment embeddings with temporal information
    
    Args:
        embeddings: Semantic embeddings (n_samples, embedding_dim)
        dates: List of datetime objects
        temporal_weight: Weight for temporal features (0.0-1.0)
    
    Returns:
        Augmented embeddings with temporal features
    """
    timestamps = np.array([d.timestamp() for d in dates])
    min_ts, max_ts = timestamps.min(), timestamps.max()
    normalized_time = (timestamps - min_ts) / (max_ts - min_ts + 1e-10)
    temporal_features = normalized_time.reshape(-1, 1) * temporal_weight
    
    augmented_embeddings = np.hstack([
        embeddings * (1 - temporal_weight),
        temporal_features
    ])
    
    return augmented_embeddings


class EmbeddingGenerator:
    """Generate embeddings for documents"""
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        logger.info(f"Loading embedding model: {config.model_name}")
        self.encoder = SentenceTransformer(config.model_name)
        self.embedding_dimension = self.encoder.get_sentence_embedding_dimension()
    
    def generate(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for texts
        
        Args:
            texts: List of text documents
            show_progress: Whether to show progress bar
        
        Returns:
            Array of embeddings
        """
        logger.info(f"Generating embeddings for {len(texts)} documents...")
        embeddings = self.encoder.encode(
            texts,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            batch_size=self.config.batch_size
        )
        return embeddings
    
    def generate_with_temporal(self, articles: List[Article], texts: List[str]) -> Dict[str, np.ndarray]:
        """
        Generate embeddings with temporal features
        
        Args:
            articles: List of Article objects
            texts: Preprocessed texts
        
        Returns:
            Dictionary mapping article_id to embedding
        """
        embeddings = self.generate(texts)
        
        dates = [article.published_date or datetime.now() for article in articles]
        augmented_embeddings = add_temporal_features(
            embeddings, 
            dates, 
            self.config.temporal_weight
        )
        
        embedding_dict = {}
        for article, embedding in zip(articles, augmented_embeddings):
            embedding_dict[article.article_id] = embedding
        
        logger.info(f"Generated embeddings for {len(embedding_dict)} articles")
        return embedding_dict
