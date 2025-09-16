import nltk
from nltk.corpus import wordnet as wn, wordnet_ic

# Download required NLTK resources - only once during setup
# nltk.download('wordnet')
# nltk.download('wordnet_ic')
# nltk.download('omw-1.4')


class StructuralSimilarity:
    def __init__(self):
        self.ic = self._compute_comprehensive_ic()
        print("Comprehensive IC computation completed")
        self.debug = True

    def _compute_comprehensive_ic(self):
        """Compute IC for all synsets using depth-based approach"""
        ic_dict = {}
        max_depth = max(synset.max_depth() for synset in wn.all_synsets())

        for synset in wn.all_synsets():
            # Depth-based IC: deeper nodes are more specific
            depth = synset.max_depth()
            ic_dict[synset] = depth / max_depth

        return ic_dict

    def jcn_distance(self, synset1, synset2):
        try:
            ic1 = self.ic[synset1]
            ic2 = self.ic[synset2]

            # Find most specific common hypernym
            common_hypernyms = synset1.lowest_common_hypernyms(synset2)
            if not common_hypernyms:
                return float('inf')

            lcs = common_hypernyms[0]
            ic_lcs = self.ic[lcs]

            # Jiang-Conrath distance
            distance = ic1 + ic2 - 2 * ic_lcs
            return max(distance, 0)  # Ensure non-negative
        except Exception as e:
            if self.debug:
                print(f"Error in JCN for {synset1}-{synset2}: {str(e)}")
            return float('inf')

    def similarity(self, word1, word2):
        # Lemmatize words to match WordNet's base forms
        word1 = self.lemmatize_word(word1)
        word2 = self.lemmatize_word(word2)

        synsets1 = wn.synsets(word1)
        synsets2 = wn.synsets(word2)

        if not synsets1 or not synsets2:
            if self.debug:
                no_syn = word1 if not synsets1 else word2
                print(f"No synsets for: {no_syn}")
            return 0.0

        min_distance = float('inf')
        for s1 in synsets1:
            for s2 in synsets2:
                dist = self.jcn_distance(s1, s2)
                if dist < min_distance:
                    min_distance = dist

        # Convert distance to similarity
        if min_distance == float('inf'):
            return 0.0
        return 1 / (1 + min_distance)

    def lemmatize_word(self, word):
        """Consistent lemmatization for all words"""
        lemma = wn.morphy(word.lower())
        if lemma:
            return lemma
        # Handle special cases
        if word.endswith('ing'):
            base = wn.morphy(word[:-3])
            return base if base else word
        return word