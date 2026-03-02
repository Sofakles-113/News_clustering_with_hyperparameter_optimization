import hashlib
import logging
from typing import List, Dict, Any
import spacy
from clustering.models.config import EntityExtractionConfig
from clustering.models.schemas import Article

logger = logging.getLogger(__name__)


class EntityExtractor:
    
    def __init__(self, config: EntityExtractionConfig):
        self.config = config
        self.nlp = None
        self._cache = {}
        
        if config.enabled:
            self._load_spacy_model()
    
    def _load_spacy_model(self) -> None:
        try:
            logger.info(f"Loading SpaCy model: {self.config.spacy_model}")
            self.nlp = spacy.load(self.config.spacy_model)
        except OSError:
            logger.warning(f"SpaCy model '{self.config.spacy_model}' not found. Downloading...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", self.config.spacy_model])
            self.nlp = spacy.load(self.config.spacy_model)
    
    def extract(self, text: str) -> str:
        if not self.config.enabled or not text:
            return text
        
        text_hash = hashlib.md5(text.encode()).hexdigest()
        if text_hash in self._cache:
            return self._cache[text_hash]
        
        try:
            doc = self.nlp(text)
            entities = [ent.text for ent in doc.ents if ent.label_ in self.config.entity_labels]
            entity_string = ' '.join(entities)
            self._cache[text_hash] = entity_string
            return entity_string
        except Exception as e:
            logger.warning(f"Entity extraction failed: {e}")
            return text
    
    def extract_batch(self, texts: List[str], batch_size: int = 100) -> List[str]:
        """Extract entities from multiple texts efficiently"""
        if not self.config.enabled:
            return texts
        
        logger.info(f"Extracting entities from {len(texts)} documents...")
        entity_texts = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_results = []
            uncached_texts = []
            uncached_indices = []
            
            for idx, text in enumerate(batch):
                text_hash = hashlib.md5(text.encode()).hexdigest()
                if text_hash in self._cache:
                    batch_results.append(self._cache[text_hash])
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(len(batch_results))
                    batch_results.append(None)
            
            if uncached_texts:
                try:
                    docs = list(self.nlp.pipe(uncached_texts, batch_size=batch_size))
                    for doc_idx, doc in enumerate(docs):
                        entities = [ent.text for ent in doc.ents if ent.label_ in self.config.entity_labels]
                        entity_string = ' '.join(entities)
                        text_hash = hashlib.md5(uncached_texts[doc_idx].encode()).hexdigest()
                        self._cache[text_hash] = entity_string
                        batch_results[uncached_indices[doc_idx]] = entity_string
                except Exception as e:
                    logger.warning(f"Batch extraction failed: {e}")
                    for idx in uncached_indices:
                        if batch_results[idx] is None:
                            batch_results[idx] = batch[idx]
            
            entity_texts.extend(batch_results)
            
            if (i + batch_size) % 500 == 0:
                logger.info(f"Processed {min(i + batch_size, len(texts))}/{len(texts)} documents")
        
        logger.info(f"Entity extraction complete. Cache size: {len(self._cache)}")
        return entity_texts


class TextPreprocessor:
    
    def __init__(self, entity_extractor: EntityExtractor, config: EntityExtractionConfig):
        self.entity_extractor = entity_extractor
        self.config = config
    
    def preprocess(self, articles: List[Article]) -> List[str]:
        """Preprocess articles with entity extraction"""
        logger.info("Preprocessing documents...")
        
        texts = [article.get_full_text() for article in articles]
        
        if not self.config.enabled:
            return texts
        
        entity_texts = self.entity_extractor.extract_batch(texts)
        
        if self.config.combine_with_original:
            processed_texts = []
            for orig, entities in zip(texts, entity_texts):
                if entities.strip():
                    repeated_entities = ' '.join([entities] * int(self.config.entity_weight))
                    combined = f"{orig} {repeated_entities}"
                else:
                    combined = orig
                processed_texts.append(combined)
        else:
            processed_texts = [entities if entities.strip() else orig 
                             for orig, entities in zip(texts, entity_texts)]
        
        return processed_texts
    
    @staticmethod
    def get_german_stopwords() -> List[str]:
        """Get comprehensive German stopwords"""
        base_stopwords = [
            'der', 'die', 'und', 'in', 'den', 'von', 'zu', 'das', 'mit', 'sich',
            'des', 'auf', 'für', 'ist', 'im', 'dem', 'nicht', 'ein', 'eine',
            'als', 'auch', 'es', 'an', 'werden', 'aus', 'er', 'hat', 'dass',
            'sie', 'nach', 'wird', 'bei', 'einer', 'um', 'am', 'sind', 'noch',
            'wie', 'einem', 'über', 'einen', 'so', 'zum', 'war', 'haben', 'nur',
            'oder', 'aber', 'vor', 'zur', 'bis', 'mehr', 'durch', 'man', 'sein',
            'wurde', 'sei', 'gegen', 'vom', 'können', 'schon', 'wenn',
            'habe', 'seine', 'dann', 'unter', 'wir', 'soll', 'ich', 'einem',
            'zwei', 'drei', 'vier', 'fünf', 'sechs', 'sieben', 'acht', 'neun', 'zehn',
            'alle', 'dieser', 'diese', 'dieses', 'jeder', 'jede', 'jedes',
            'welche', 'welcher', 'welches', 'dort', 'hier', 'wo', 'wann', 'warum',
            'während', 'ohne', 'binnen', 'seit', 'trotz', 'wegen', 'dank',
            'heute', 'morgen', 'gestern', 'uhr', 'jahr', 'jahren', 'monat', 'monaten',
            'woche', 'wochen', 'tag', 'tage', 'tagen', 'stunde', 'stunden',
            'minute', 'minuten', 'sekunde', 'sekunden', 'zeit', 'zeiten',
            'januar', 'februar', 'märz', 'april', 'mai', 'juni', 'juli',
            'august', 'september', 'oktober', 'november', 'dezember',
            'montag', 'dienstag', 'mittwoch', 'donnerstag', 'freitag', 'samstag', 'sonntag',
            'news', 'nachrichten', 'bericht', 'meldung', 'artikel',
            'aktuell', 'neu', 'neue', 'neuer', 'neues',
            'weitere', 'weiterer', 'weiteres', 'ersten', 'erste', 'erster',
            'letzten', 'letzte', 'letzter', 'nächste', 'nächster', 'nächstes',
            'eins', 'einmal', 'zweimal', 'dreimal', 'mehrere', 'viele', 'wenige',
            'hundert', 'tausend', 'million', 'millionen', 'milliarde', 'milliarden',
            'sagte', 'sagt', 'sagen', 'teilte', 'teilt', 'mitteilen', 'werde', 'wurden',
            'seien', 'ihre', 'geht', 'will', 'ihren', 'wollte',
            'berichtet', 'berichten', 'meldete', 'meldet', 'melden', 'steht',
            'erklärte', 'erklärt', 'erklären', 'bestätigte', 'bestätigt', 'bestätigen',
            'innerhalb', 'außerhalb', 'oberhalb', 'unterhalb', 'inmitten',
            'angaben', 'mitteilte', 'sprach', 'sprecher', 'sprecherin', 'hieß',
            'laut', 'demnach', 'zufolge', 'berichten', 'berichtet', 'meldete',
            'meldet', 'informationen', 'quelle', 'quellen', 'medien',
            'wurde', 'worden', 'sollte', 'sollen', 'müsse', 'müssen',
            'könne', 'können', 'wolle', 'wollen', 'dürfe', 'dürfen',
            'sowie', 'sowohl', 'jedoch', 'allerdings', 'zudem', 'außerdem',
            'dennoch', 'trotzdem', 'daher', 'deshalb', 'deswegen',
            'inzwischen', 'mittlerweile', 'bisher', 'zunächst', 'bereits',
            'künftig', 'zukünftig', 'demnächst', 'voraussichtlich',
            'vergangenen', 'kommenden', 'nächsten', 'laufenden',
            'rund', 'etwa', 'circa', 'knapp', 'fast', 'über', 'unter',
            'zwischen', 'innerhalb', 'außerhalb', 'nahe', 'unweit',
            'neue', 'neuen', 'neuer', 'neues', 'weitere', 'weiteren',
            'besondere', 'besonderen', 'verschiedene', 'verschiedenen',
            'zahlreiche', 'zahlreichen', 'mehrere', 'mehreren',
            'bundeskanzler', 'bundesaußenminister', 'ministerpräsident', 'regierungschef',
            'ministerpräsidenten', 'politiker', 'opposition', 'regierung', 'parlament',
            'länder', 'land', 'staat', 'staaten', 'vertreter', 'präsident', 'präsidenten',
            'aufgerufen', 'protestiert', 'mitgeteilt', 'getroffen', 'heißt', 'betroffen',
            'unterstützt', 'genommen', 'kommen', 'sehen', 'stellen',
            'politischen', 'politische', 'internationalen', 'internationale',
            'europäischen', 'europäische',
            'entscheidung', 'unterstützung', 'zustimmung', 'gemeinschaft', 'kommission',
        ]
        
        single_chars = [chr(i) for i in range(ord('a'), ord('z')+1)]
        numbers = [str(i) for i in range(0, 100)]
        
        return base_stopwords + single_chars + numbers
