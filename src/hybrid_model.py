import math

import numpy as np
from nltk.corpus import wordnet as wn

class HybridSimilarity:
    def __init__(self, struct_model, dist_model):
        self.struct = struct_model
        self.dist = dist_model
        self.calibration_factors = self.calibrate()

    def calibrate(self):
        calibration_factors = {}

        for word in self.dist.vocab:
            base_word = self.struct.lemmatize_word(word)
            synsets = wn.synsets(base_word)

            if not synsets:
                calibration_factors[word] = 1.0
                continue

            # Get all related words (lemmas and hyponyms)
            related_words = set()
            for synset in synsets:
                # Add lemmas
                for lemma in synset.lemmas():
                    lemma_name = lemma.name().lower().replace('_', ' ')
                    if lemma_name != word and lemma_name in self.dist.word2idx:
                        related_words.add(lemma_name)

                # Add hyponyms (more specific terms)
                for hypo in synset.hyponyms():
                    for lemma in hypo.lemmas():
                        lemma_name = lemma.name().lower().replace('_', ' ')
                        if lemma_name in self.dist.word2idx:
                            related_words.add(lemma_name)

            # Calculate calibration factor
            ratios = []
            for rword in related_words:
                struct_sim = self.struct.similarity(word, rword)
                dist_sim = self.dist.similarity(word, rword)

                if dist_sim > 0.01 and struct_sim > 0.01:
                    ratio = struct_sim / dist_sim
                    ratios.append(ratio)

            if ratios:
                calibration_factors[word] = np.median(ratios)
            else:
                calibration_factors[word] = 1.0

        return calibration_factors

    def hybrid_score(self, word1, word2):
        # Ensure non-negative inputs
        s_sim = max(0, self.struct.similarity(word1, word2))
        d_sim = max(0, self.dist.similarity(word1, word2))

        # Get calibration factors
        cal1 = self.calibration_factors.get(word1, 1.0)
        cal2 = self.calibration_factors.get(word2, 1.0)

        # Apply calibration (geometric mean)
        calibrated_d_sim = max(0, d_sim * math.sqrt(cal1 * cal2))

        # Handle zero denominator
        if s_sim + calibrated_d_sim == 0:
            return 0.0

        # Harmonic mean combination
        hybrid = (2 * s_sim * calibrated_d_sim) / (s_sim + calibrated_d_sim)
        return min(1.0, max(0, hybrid))  # Clamp between 0-1
