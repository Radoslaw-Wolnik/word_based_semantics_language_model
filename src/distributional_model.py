import numpy as np
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import lil_matrix, csr_matrix
import math
import matplotlib.pyplot as plt


class DistributionalModel:
    def __init__(self, corpus_path, window_size=3, vocab_size=500, reduced_dim=100):
        self.window_size = window_size
        self.vocab_size = vocab_size
        self.reduced_dim = reduced_dim
        self.build_cooccurrence_matrix(corpus_path)
        self.compute_ppmi()
        self.apply_svd()

    def build_cooccurrence_matrix(self, path):
        # Step 1: Read small corpus and build vocabulary
        tokens = []
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                tokens.extend(line.strip().lower().split())

        # Create limited vocabulary from small corpus
        vocab_counts = {}
        for token in tokens:
            vocab_counts[token] = vocab_counts.get(token, 0) + 1

        # Get top N most frequent words
        sorted_vocab = sorted(vocab_counts.items(), key=lambda x: x[1], reverse=True)
        self.vocab = [word for word, count in sorted_vocab[:self.vocab_size]]
        self.word2idx = {word: idx for idx, word in enumerate(self.vocab)}

        # Initialize sparse co-occurrence matrix
        size = len(self.vocab)
        self.matrix = lil_matrix((size, size), dtype=np.float32)

        # Populate matrix with co-occurrence counts
        for i, target in enumerate(tokens):
            if target not in self.word2idx:
                continue
            target_idx = self.word2idx[target]

            # Context window
            start = max(0, i - self.window_size)
            end = min(len(tokens), i + self.window_size + 1)
            context = tokens[start:i] + tokens[i + 1:end]

            for c in context:
                if c in self.word2idx:
                    context_idx = self.word2idx[c]
                    self.matrix[target_idx, context_idx] += 1

        non_zero = self.matrix.count_nonzero()
        print(f"Co-occurrence matrix non-zero entries: {non_zero}")
        # Convert to efficient CSR format
        self.matrix = self.matrix.tocsr()

    def compute_ppmi(self):
        # Compute PPMI using sparse matrix operations
        total = self.matrix.sum()
        row_sums = np.array(self.matrix.sum(axis=1)).flatten()
        col_sums = np.array(self.matrix.sum(axis=0)).flatten()

        # Create sparse PPMI matrix
        self.ppmi = self.matrix.copy().tocoo()
        ppmi_data = []

        for i, j, count in zip(self.ppmi.row, self.ppmi.col, self.ppmi.data):
            if count > 0:
                p_ij = count / total
                p_i = row_sums[i] / total
                p_j = col_sums[j] / total

                # Avoid division by zero
                if p_i * p_j > 0:
                    pmi = math.log(p_ij / (p_i * p_j))
                    ppmi_data.append(max(pmi, 0))
                else:
                    ppmi_data.append(0)

        # Create new sparse matrix with PPMI values
        self.ppmi = csr_matrix((ppmi_data, (self.ppmi.row, self.ppmi.col)),
                               shape=self.ppmi.shape)

    def apply_svd(self):
        # Apply dimensionality reduction
        svd = TruncatedSVD(n_components=self.reduced_dim, random_state=42)
        self.reduced_vectors = svd.fit_transform(self.ppmi)

        # Print explained variance for debugging
        explained_variance = svd.explained_variance_ratio_.sum()
        print(f"SVD reduced to {self.reduced_dim} dims, explained variance: {explained_variance:.2f}")

    def similarity(self, word1, word2):
        if word1 not in self.word2idx or word2 not in self.word2idx:
            return 0.0

        idx1 = self.word2idx[word1]
        idx2 = self.word2idx[word2]
        vec1 = self.reduced_vectors[idx1]
        vec2 = self.reduced_vectors[idx2]

        # Cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0
        return max(0, dot_product / (norm1 * norm2))  # Clip negative values

    def visualize_vectors(self, words=None):
        # Reduce to 2D for visualization
        if self.reduced_dim > 2:
            svd_2d = TruncatedSVD(n_components=2)
            vectors_2d = svd_2d.fit_transform(self.reduced_vectors)
        else:
            vectors_2d = self.reduced_vectors

        plt.figure(figsize=(12, 8))

        # Plot all words or specific subset
        if words is None:
            words = self.vocab[:20]  # First 20 words

        for word in words:
            if word in self.word2idx:
                idx = self.word2idx[word]
                x, y = vectors_2d[idx]
                plt.scatter(x, y, color='blue')
                plt.text(x + 0.02, y + 0.02, word, fontsize=9)

        plt.title("Word Embeddings Visualization")
        plt.xlabel("Dimension 1")
        plt.ylabel("Dimension 2")
        plt.grid(True, alpha=0.3)
        plt.show()
