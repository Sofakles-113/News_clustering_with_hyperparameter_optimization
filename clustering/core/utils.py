import logging
import numpy as np
import json

logger = logging.getLogger(__name__)


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types"""
    
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return super().default(obj)


def safe_similarity_score(score: float) -> float:
    """
    Clamp similarity score to PostgreSQL double precision safe range.
    Prevents subnormal float values from causing storage errors.
    
    Args:
        score: Raw similarity/probability score
    
    Returns:
        Safe float value for database storage
    """
    FLOAT8_MIN_POSITIVE = 1e-300  # Safe minimum for PostgreSQL
    FLOAT8_MAX = 1.7976931348623157e+308
    
    if score is None:
        return 0.0
    
    try:
        score = float(score)
    except (ValueError, TypeError):
        return 0.0
    
    # Handle NaN and Inf
    if np.isnan(score) or np.isinf(score):
        return 0.0
    
    # Clamp subnormal values to 0.0
    if abs(score) < FLOAT8_MIN_POSITIVE:
        return 0.0
    
    if score > FLOAT8_MAX:
        return 1.0
    if score < -FLOAT8_MAX:
        return -1.0
    
    return score


def parse_german_timestamp(timestamp_str: str) -> str:
    """Parse German timestamp format to ISO format"""
    from datetime import datetime
    import re
    
    if not timestamp_str:
        return None
    
    try:
                
        if re.match(r'\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}', timestamp_str):
            dt = datetime.strptime(timestamp_str, "%d.%m.%Y %H:%M")
            return dt.isoformat()
        
        if re.match(r'\d{4}-\d{2}-\d{2}', timestamp_str):
            return timestamp_str
        
        logger.warning(f"Could not parse timestamp: {timestamp_str}")
        return None
        
    except ValueError as e:
        logger.warning(f"Timestamp parsing error for '{timestamp_str}': {e}")
        return None
