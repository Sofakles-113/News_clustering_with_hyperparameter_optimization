from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime
import numpy as np


@dataclass
class Article:
    article_id: str
    headline: str
    content: str
    published_date: Optional[datetime] = None
    scraped_at: Optional[datetime] = None
    source: Optional[str] = None
    processing_status: str = "raw"
    
    def get_full_text(self) -> str:
        return f"{self.headline} {self.content}"


@dataclass
class Cluster:
    cluster_id: str
    cluster_name: str
    cluster_description: str = ""
    num_articles: int = 0
    cluster_type: str = "semantic"
    clustering_params: Dict[str, Any] = field(default_factory=dict)
    created_at: Optional[datetime] = None


@dataclass
class ArticleCluster:
    article_id: str
    cluster_id: str
    similarity_score: float
    created_at: Optional[datetime] = None


@dataclass
class OptimizationResult:
    study_name: str
    best_params: Dict[str, Any]
    best_score: float
    best_metrics: Dict[str, Any]
    n_trials: int
    created_at: Optional[datetime] = None


@dataclass
class ClusteringSummary:
    total_clusters: int
    clusters: List[Dict[str, Any]] = field(default_factory=list)
    total_articles: int = 0
    avg_cluster_size: float = 0.0
