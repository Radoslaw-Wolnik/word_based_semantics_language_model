# Test with your corpus
from word_based_semantics.src.distributional_model import DistributionalModel
from word_based_semantics.src.evaluate import evaluate_models
from word_based_semantics.src.hybrid_model import HybridSimilarity
from word_based_semantics.src.structural_similarity import StructuralSimilarity

CORPUS_PATH = "res/processed_wiki.txt"

if __name__ == "__main__":
    # Preprocess corpus once
    # preprocess_corpus("res/tiny_corpus.txt", "res/processed_corpus.txt")

    # Initialize models
    struct_model = StructuralSimilarity()
    dist_model = DistributionalModel(CORPUS_PATH,
                                     window_size=5, # 5 was good, for smaller data: 3
                                     vocab_size=10000, # for smaller data: 400
                                     reduced_dim=300) # prev 40, for smaller data: 10

    hybrid_model = HybridSimilarity(struct_model, dist_model)

    # words =  dist_model.vocab
    # words = hybrid_model.calibration_factors.keys()
    # print("Distributional vocab:", words)
    # print("Vocab size:", len(words))

    # 1. Run structural tests
    print("=== Structural Similarity Test ===")
    struct_test_pairs = [
        ("dog", "cat"), ("car", "automobile"), ("jump", "leap"),
        ("computer", "machine"), ("fast", "quick"), ("dog", "canine"),
        ("intelligence", "learning")
    ]
    for word1, word2 in struct_test_pairs:
        sim = struct_model.similarity(word1, word2)
        print(f"{word1}-{word2}: {sim:.4f}")

    # 2. Run hybrid comparisons
    print("\n=== Hybrid Model Test ===")
    hybrid_test_pairs = [
        ("fox", "dog"), ("quick", "fast"), ("computer", "machine"),
        ("jump", "jump"), ("fox", "computer"), ("dog", "canine"),
        ("intelligence", "learning")
    ]
    for word1, word2 in hybrid_test_pairs:
        struct_sim = struct_model.similarity(word1, word2)
        dist_sim = dist_model.similarity(word1, word2)
        hybrid_sim = hybrid_model.hybrid_score(word1, word2)
        print(f"{word1}-{word2}:")
        print(f"  Structural: {struct_sim:.4f}")
        print(f"  Distributional: {dist_sim:.4f}")
        print(f"  Hybrid: {hybrid_sim:.4f}\n")

    # 3. Evaluate on benchmark dataset
    print("\n=== Benchmark Evaluation ===")
    evaluation_results = evaluate_models(
        struct_model,
        dist_model,
        hybrid_model,
        "res/wordsim353crowd.csv"
    )

    # 4. Visualization
    # dist_model.visualize_vectors(words=[
    #     "fox", "dog", "computer", "jump",
    #     "intelligence", "learning", "quick", "machine"
    # ])