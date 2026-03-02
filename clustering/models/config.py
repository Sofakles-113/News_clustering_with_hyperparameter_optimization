from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PostgresConfig:
    host: str = "localhost"
    database: str = "political_discourse"
    user: str = "postgres"
    password: str = "your_password"
    port: str = "5432"


@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    temporal_weight: float = 0.1
    batch_size: int = 32


@dataclass
class EntityExtractionConfig:
    enabled: bool = True
    spacy_model: str = "de_core_news_md"
    entity_labels: List[str] = field(default_factory=lambda: ["PER", "LOC", "ORG", "GPE"])
    entity_weight: float = 3.0
    combine_with_original: bool = True


@dataclass
class ClusteringConfig:
    # UMAP parameters
    n_neighbors: int = 15
    n_components: int = 5
    min_dist: float = 0.0
    
    # HDBSCAN parameters
    min_cluster_size: int = 5
    min_samples: int = 3
    
    # Vectorizer parameters
    ngram_max: int = 2
    min_df: int = 3
    max_df: float = 0.8
    
    # c-TF-IDF parameters
    reduce_frequent_words: bool = True
    bm25_weighting: bool = True
    
    # BERTopic parameters
    top_n_words: int = 10
    min_topic_size: int = 5
    calculate_probabilities: bool = True


@dataclass
class OptimizationConfig:
    n_trials: int = 50
    timeout: int = 3600
    study_name: str = "bertopic_optimization"
    
    # Parameter ranges for optimization
    n_neighbors_range: tuple = field(default_factory=lambda: (5, 50))
    n_components_range: tuple = field(default_factory=lambda: (3, 15))
    min_dist_range: tuple = field(default_factory=lambda: (0.0, 0.3))
    min_cluster_size_range: tuple = field(default_factory=lambda: (3, 20))
    min_samples_range: tuple = field(default_factory=lambda: (1, 10))
    temporal_weight_range: tuple = field(default_factory=lambda: (0.0, 0.3))


@dataclass
class LLMConfig:
    enabled: bool = False
    ollama_url: str = "http://localhost:11434/v1"
    ollama_model: str = "gemma2:2b"


@dataclass
class PipelineConfig:
    postgres: PostgresConfig = field(default_factory=PostgresConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    entity_extraction: EntityExtractionConfig = field(default_factory=EntityExtractionConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
