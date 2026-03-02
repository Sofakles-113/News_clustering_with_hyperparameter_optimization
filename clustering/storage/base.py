from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np
from clustering.models.schemas import Article, Cluster, ArticleCluster, OptimizationResult


class StorageBackend(ABC):
    """Abstract base class for storage backends"""
    
    @abstractmethod
    def connect(self) -> None:
        """Establish connection to storage"""
        pass
    
    @abstractmethod
    def disconnect(self) -> None:
        """Close connection to storage"""
        pass
    
    @abstractmethod
    def setup_tables(self, embedding_dimension: int) -> None:
        """Create necessary tables/collections"""
        pass
    
    @abstractmethod
    def store_articles(self, articles: List[Article]) -> None:
        """Store articles"""
        pass
    
    @abstractmethod
    def store_embeddings(self, embeddings: Dict[str, np.ndarray], model_name: str) -> None:
        """Store embeddings"""
        pass
    
    @abstractmethod
    def store_clusters(self, clusters: List[Cluster]) -> None:
        """Store cluster definitions"""
        pass
    
    @abstractmethod
    def store_article_clusters(self, article_clusters: List[ArticleCluster]) -> None:
        """Store article-cluster relationships"""
        pass
    
    @abstractmethod
    def store_optimization_results(self, results: OptimizationResult) -> None:
        """Store optimization results"""
        pass
    
    @abstractmethod
    def get_clustering_summary(self) -> Dict[str, Any]:
        """Retrieve clustering summary"""
        pass
