import logging
from typing import Dict, List
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

logger = logging.getLogger(__name__)


class ClusteringMetrics:
    
    @staticmethod
    def calculate(embeddings: np.ndarray, 
                  topics: List[int],
                  probabilities: np.ndarray = None) -> Dict[str, float]:
        # Filter out outliers (-1 topics)
        mask = np.array(topics) != -1
        filtered_embeddings = embeddings[mask]
        filtered_topics = np.array(topics)[mask]
        
        metrics = {}
        
        if len(filtered_topics) > 0 and len(np.unique(filtered_topics)) > 1:
            try:
                metrics['silhouette'] = silhouette_score(
                    filtered_embeddings,
                    filtered_topics,
                    sample_size=min(5000, len(filtered_topics))
                )
            except Exception as e:
                logger.warning(f"Silhouette score failed: {e}")
                metrics['silhouette'] = -1
            
            try:
                metrics['davies_bouldin'] = davies_bouldin_score(
                    filtered_embeddings,
                    filtered_topics
                )
            except Exception as e:
                logger.warning(f"Davies-Bouldin failed: {e}")
                metrics['davies_bouldin'] = float('inf')
            
            try:
                metrics['calinski_harabasz'] = calinski_harabasz_score(
                    filtered_embeddings,
                    filtered_topics
                )
            except Exception as e:
                logger.warning(f"Calinski-Harabasz failed: {e}")
                metrics['calinski_harabasz'] = 0
        else:
            metrics['silhouette'] = -1
            metrics['davies_bouldin'] = float('inf')
            metrics['calinski_harabasz'] = 0
        
        unique_topics = np.unique(topics)
        n_topics = len(unique_topics[unique_topics != -1])
        n_outliers = np.sum(np.array(topics) == -1)
        outlier_ratio = n_outliers / len(topics) if len(topics) > 0 else 0
        
        metrics['n_topics'] = n_topics
        metrics['n_outliers'] = n_outliers
        metrics['outlier_ratio'] = outlier_ratio
        
        if n_topics > 0:
            topic_sizes = []
            for topic_id in unique_topics:
                if topic_id != -1:
                    topic_sizes.append(np.sum(np.array(topics) == topic_id))
            metrics['avg_topic_size'] = float(np.mean(topic_sizes))
            metrics['std_topic_size'] = float(np.std(topic_sizes))
        else:
            metrics['avg_topic_size'] = 0.0
            metrics['std_topic_size'] = 0.0
        
        if probabilities is not None and len(probabilities) > 0:
            try:
                if probabilities.ndim == 2:
                    max_probs = np.max(probabilities[mask], axis=1)
                    metrics['avg_confidence'] = float(np.mean(max_probs))
                    metrics['min_confidence'] = float(np.min(max_probs))
                else:
                    metrics['avg_confidence'] = float(np.mean(probabilities[mask]))
                    metrics['min_confidence'] = float(np.min(probabilities[mask]))
            except Exception as e:
                logger.warning(f"Probability metrics failed: {e}")
                metrics['avg_confidence'] = 0.0
                metrics['min_confidence'] = 0.0
        else:
            metrics['avg_confidence'] = 0.0
            metrics['min_confidence'] = 0.0
        
        return metrics
