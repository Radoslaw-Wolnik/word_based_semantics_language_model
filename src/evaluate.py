def evaluate_models(struct_model, dist_model, hybrid_model, dataset_path="res/wordsim353crowd.csv"):
    human_scores = []
    struct_scores = []
    dist_scores = []
    hybrid_scores = []
    skipped_pairs = 0
    valid_pairs = 0

    with open(dataset_path) as f:
        # Skip header line
        next(f)

        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 3:
                continue

            try:
                word1, word2, human_score = parts[0], parts[1], float(parts[2])
            except ValueError:
                skipped_pairs += 1
                continue

            w1 = word1.strip().lower()
            w2 = word2.strip().lower()

            # Collect scores
            human_scores.append(human_score)
            struct_scores.append(float(struct_model.similarity(w1, w2)))
            dist_scores.append(float(dist_model.similarity(w1, w2)))
            hybrid_scores.append(float(hybrid_model.hybrid_score(w1, w2)))
            valid_pairs += 1

    print(f"Evaluated {valid_pairs} pairs, skipped {skipped_pairs} pairs")

    from scipy.stats import spearmanr
    results = {}

    # Structural correlation
    if any(score > 0 for score in struct_scores):
        results["Structural"] = spearmanr(human_scores, struct_scores).correlation # expected two ints
    else:
        results["Structural"] = float('nan')

    # Distributional correlation
    if any(score > 0 for score in dist_scores):
        results["Distributional"] = spearmanr(human_scores, dist_scores).correlation
    else:
        results["Distributional"] = float('nan')

    # Hybrid correlation
    if any(score > 0 for score in hybrid_scores):
        results["Hybrid"] = spearmanr(human_scores, hybrid_scores).correlation
    else:
        results["Hybrid"] = float('nan')

    # Print results
    print("\n=== Evaluation Results ===")
    print(f"{'Model':<15} | {'Spearman Correlation':<20}")
    print("-" * 35)
    for model, corr in results.items():
        print(f"{model:<15} | {corr:.4f}")

    return results, valid_pairs
