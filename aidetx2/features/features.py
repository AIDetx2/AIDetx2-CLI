import math
from collections import Counter
import string
import nltk
from nltk.tokenize import word_tokenize
import numpy as np
from wordfreq import word_frequency
from sklearn.metrics.pairwise import cosine_similarity
import textstat
import zstandard as zstd
import lzma
import bz2



class Features:

    def _compress_lzma(self, data: bytes) -> int:
        """Compress bytes using LZMA and return compressed size."""
        return len(lzma.compress(data, preset=6))

    def _compress_bz2(self, data: bytes) -> int:
        """Compress bytes using bz2 and return compressed size."""
        return len(bz2.compress(data, compresslevel=9))

    def __init__(self):
        self.reference_models = {}
        self._cctx = zstd.ZstdCompressor(level=3)

    FUNCTION_WORDS = set([
        "the","a","an","in","on","at","to","for","of","and","or","but",
        "is","are","was","were","be","been","it","this","that","these",
        "those","i","you","he","she","we","they"
    ])

    HEDGE_WORDS = set([
        "perhaps","potentially","might","may","could","possibly","generally",
        "typically","often","usually","somewhat","fairly","rather","quite",
        "apparently","presumably","likely","unlikely","suggest","tend"
    ])

    TRANSITION_PHRASES = [
        "furthermore","moreover","additionally","however","nevertheless",
        "consequently","therefore","thus","in conclusion","in summary",
        "notably","importantly","specifically","in contrast","on the other hand"
    ]

    def compression_ratio(self, text: str, order=1):
        """Compression ratio using zstd. order param kept for API compatibility."""
        if not text:
            return None
        data = text.encode("utf-8")
        compressed = self._cctx.compress(data)
        #print("Original bytes:", len(data))
        #print("Compressed bytes:", len(compressed))
        #print("Ratio:", len(compressed) / len(data))
        data = text.encode("utf-8")
        #print(data[:50])
        #print(list(data[:50]))
        return len(compressed) / len(data)
    
    def ncsd(self, text: str, reference_bytes: bytes = None,
         compressor: str = "", max_ref_bytes: int = 8192) -> float:
        """
        NCSD as defined by professor:
        NCSD(A, B) = (C(A,B) - C(A)) / C(B)

        A = text being analyzed
        B = reference corpus (human or AI)

        Low value = A is similar to B (reference explains A well)
        High value = A is dissimilar to B
        """
        if not text:
            return None

        text_bytes = text.encode("utf-8")  # A

        if reference_bytes is None:
            return self.compression_ratio(text)

        ref = reference_bytes[:max_ref_bytes]  # B

        if compressor == "lzma":
            c_ab = self._compress_lzma(text_bytes + ref)
            c_a  = self._compress_lzma(text_bytes)
            c_b  = self._compress_lzma(ref)
        elif compressor == "bz2":
            c_ab = self._compress_bz2(text_bytes + ref)
            c_a  = self._compress_bz2(text_bytes)
            c_b  = self._compress_bz2(ref)
        else:
            #print("wn3wfi3uhg3euio4ynn3w54uhniyutejnhientjZSTD")
            c_ab = len(self._cctx.compress(text_bytes + ref))
            c_a  = len(self._cctx.compress(text_bytes))
            c_b  = len(self._cctx.compress(ref))

        if c_b == 0:
            return None

        return (c_ab - c_a) / c_b
    
    def ncd(self, text: str, reference_bytes: bytes = None,
        compressor: str = "lzma", max_ref_bytes: int = 65536) -> float:
        """
        NCD(x,y) = (C(xy) - min(C(x),C(y))) / max(C(x),C(y))

        compressor: 'lzma' (best for short texts) | 'bz2' | 'zstd'
        max_ref_bytes: cap reference to avoid drowning out text signal
        """
        if not text:
            return None

        text_bytes = text.encode("utf-8")

        if reference_bytes is None:
            return self.compression_ratio(text)

        ref = reference_bytes[:max_ref_bytes]

        if compressor == "lzma":
            c_combined = self._compress_lzma(ref + text_bytes)
            c_ref      = self._compress_lzma(ref)
            c_text     = self._compress_lzma(text_bytes)
        elif compressor == "bz2":
            c_combined = self._compress_bz2(ref + text_bytes)
            c_ref      = self._compress_bz2(ref)
            c_text     = self._compress_bz2(text_bytes)
        else:  # zstd fallback
            c_combined = len(self._cctx.compress(ref + text_bytes))
            c_ref      = len(self._cctx.compress(ref))
            c_text     = len(self._cctx.compress(text_bytes))

        min_c = min(c_ref, c_text)
        max_c = max(c_ref, c_text)
        return (c_combined - min_c) / max_c if max_c > 0 else None

    def entropy_ratio(self, text: str, order=1):
        """Ratio between zstd-based entropy estimate and Shannon entropy."""
        if not text:
            return 0
        char_counter = Counter(text)
        shannon = self.shannon_entropy(char_counter)
        if shannon == 0:
            return 0
        markov_entropy = self.compression_ratio(text) * 8
        return markov_entropy / shannon

    def shannon_entropy(self, char_counter):
        """Computes Shannon entropy using pre-computed character counter."""
        if not char_counter:
            return 0
        total_chars = sum(char_counter.values())
        return -sum((count / total_chars) * math.log2(count / total_chars) for count in char_counter.values())

    def average_word_length(self, words, word_count=None):
        """Calculates the average word length using pre-split words."""
        if not words:
            return 0
        word_count = word_count if word_count is not None else len(words)
        return sum(len(word) for word in words) / word_count

    def lexical_richness(self, words, word_count=None):
        """Computes lexical richness using pre-split words."""
        if not words:
            return 0
        word_count = word_count if word_count is not None else len(words)
        return len(set(words)) / word_count

    def average_sentence_length(self, text:str):
        """Computes average sentence length in words."""
        sentences = text.split('.')
        words = [sentence.split() for sentence in sentences]
        return 0 if not words else sum(len(sentence) for sentence in words) / len(words)
    
    def punctuation_density(self, text:str, text_length=None):
        """Calculates the ratio of punctuation characters to total characters using cached length."""
        if not text:
            return 0
        text_length = text_length if text_length is not None else len(text)
        return sum(1 for char in text if char in string.punctuation) / text_length
    
    def repetition_rate(self, words):
        """Ratio of repeated words to total words. High in AI text."""
        if not words:
            return 0
        counts = Counter(words)
        repeated = sum(c for c in counts.values() if c > 1)
        return repeated / len(words)
    
    def bigram_repetition_rate(self, words):
        """Ratio of repeated bigrams. Captures phrase-level repetition."""
        if len(words) < 2:
            return 0
        bigrams = [(words[i], words[i+1]) for i in range(len(words) - 1)]
        counts = Counter(bigrams)
        repeated = sum(c for c in counts.values() if c > 1)
        return repeated / len(bigrams)
    
    def burstiness(self, words):
        """
        Measures how bursty word usage is (clustered vs uniform).
        B = (std - mean) / (std + mean) of inter-occurrence gaps.
        Human text tends to be more bursty than AI text.
        """
        if not words:
            return 0
        counts = Counter(words)
        # Only consider words that appear more than once
        gaps = []
        for word, count in counts.items():
            if count < 2:
                continue
            positions = [i for i, w in enumerate(words) if w == word]
            gaps.extend([positions[i+1] - positions[i] for i in range(len(positions)-1)])
        if not gaps:
            return 0
        mu, sigma = np.mean(gaps), np.std(gaps)
        return (sigma - mu) / (sigma + mu) if (sigma + mu) > 0 else 0
    
    def pos_distribution(self, text):
        """
        Returns normalized counts of key POS tags.
        Requires nltk — call nltk.download('averaged_perceptron_tagger') once.
        """
        tokens = word_tokenize(text)
        tags = nltk.pos_tag(tokens)
        counts = Counter(tag for _, tag in tags)
        total = len(tags) if tags else 1
        # Key tags: nouns, verbs, adjectives, adverbs, pronouns
        key_tags = ['NN', 'NNS', 'NNP', 'VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ',
                    'JJ', 'RB', 'PRP', 'DT', 'IN']
        return {tag: counts.get(tag, 0) / total for tag in key_tags}
    
    def sentence_length_variance(self, text):
        """
        Variance in sentence lengths. AI text tends to have lower variance
        (more uniform sentence structure).
        """
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if len(sentences) < 2:
            return 0
        lengths = [len(s.split()) for s in sentences]
        return float(np.var(lengths))
    
    def hapax_ratio(self, words):
        """Ratio of words appearing exactly once. Low in AI text (less vocabulary risk-taking)."""
        counts = Counter(words)
        return sum(1 for c in counts.values() if c == 1) / len(words) if words else 0

    def uncommon_word_ratio(self, words, threshold=1e-6, lang="en"):
        """Ratio of low-frequency words. AI tends to use safer, more common vocabulary."""
        if not words:
            return 0
        rare = sum(1 for w in words if word_frequency(w.lower(), lang) < threshold)
        return rare / len(words)

    def zipf_deviation(self, words):
        """
        KL divergence between observed word frequency distribution and ideal Zipf.
        AI text often deviates less from Zipf (more 'average' distribution).
        """
        if not words:
            return 0
        counts = Counter(words)
        observed = np.array(sorted(counts.values(), reverse=True), dtype=float)
        observed /= observed.sum()
        ranks = np.arange(1, len(observed) + 1)
        zipf = 1.0 / ranks
        zipf /= zipf.sum()
        # KL divergence (clip to avoid log(0))
        observed = np.clip(observed, 1e-10, None)
        zipf = np.clip(zipf[:len(observed)], 1e-10, None)
        return float(np.sum(observed * np.log(observed / zipf)))

    def semantic_similarity_to_reference(self, text, reference_embeddings, model=None):
        """
        Cosine similarity between text embedding and mean of reference corpus embeddings.
        Call once per corpus to pre-compute reference_embeddings.
        """
        if model is None:
            model = SentenceTransformer("all-MiniLM-L6-v2")
        emb = model.encode([text])
        return float(cosine_similarity(emb, reference_embeddings.mean(axis=0, keepdims=True))[0][0])

    """ def perplexity(self, text: str, order=1):
        PPM-based perplexity. AI text tends to have lower, more uniform perplexity
        since it generates high-probability sequences.
        if not text:
            return None
        try:
            model = vomm.ppm()
            data = [ord(c) for c in text]
            model.fit(data, d=order)
            log_prob = model.logpdf(data) / math.log(2)
            return 2 ** (-log_prob / len(data))
        except Exception as e:
            print(f"Warning: perplexity failed: {e}", flush=True)
            return None """
        
    def perplexity(self, text: str, order=1):
        """
        Perplexity approximation via compression ratio.
        Lower compression = more predictable = lower perplexity (AI signal).
        order param kept for API compatibility.
        """
        if not text:
            return None
        ratio = self.compression_ratio(text)
        if ratio is None:
            return None
        return 2 ** (ratio * 8)
    
    def lexical_density(self, words):
        """Ratio of content words to total words. AI text tends to be higher (more formal)."""
        if not words:
            return 0
        content = sum(1 for w in words if w.lower() not in self.FUNCTION_WORDS)
        return content / len(words)

    def semantic_coherence(self, text, model=None):
        if model is None:
            model = SentenceTransformer("all-MiniLM-L6-v2")
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if len(sentences) < 2:
            return {"coherence_mean": 0, "coherence_variance": 0}
        embeddings = model.encode(sentences)
        similarities = [
            cosine_similarity([embeddings[i]], [embeddings[i+1]])[0][0]
            for i in range(len(embeddings) - 1)
        ]
        return {
            "coherence_mean":     float(np.mean(similarities)),
            "coherence_variance": float(np.var(similarities))
        }
    
    def vocabulary_richness_per100(self, words):
        """Unique words in first 100 tokens. More stable than TTR at varying lengths."""
        if not words:
            return 0
        sample = words[:100]
        return len(set(sample))
    
    def hedge_word_ratio(self, words):
        """AI text overuses hedging language."""
        if not words:
            return 0
        return sum(1 for w in words if w.lower() in self.HEDGE_WORDS) / len(words)

    def transition_phrase_density(self, text):
        """AI text overuses formal transitional phrases."""
        text_lower = text.lower()
        count = sum(text_lower.count(p) for p in self.TRANSITION_PHRASES)
        words = text.split()
        return count / len(words) if words else 0
    
    def readability_scores(self, text: str):
        """Flesch-Kincaid, Gunning Fog, SMOG readability scores."""
        return {
            "flesch_reading_ease": textstat.flesch_reading_ease(text),
            "gunning_fog":         textstat.gunning_fog(text),
            "smog_index":          textstat.smog_index(text),
        }