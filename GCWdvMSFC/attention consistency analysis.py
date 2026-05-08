import numpy as np
from scipy import stats
import os


def load_evaluation_data():
    """Load the .npy datasets provided in the repository."""
    files = {
        'long_term': 'long-term trend demo.npy',
        'short_term': 'short-term period demo.npy',
        'expert': 'empirical knowledge demo.npy'
    }

    data = {}
    for key, filename in files.items():
        if os.path.exists(filename):
            data[key] = np.load(filename)
            print(f"[SUCCESS] Loaded {filename}, Shape: {data[key].shape}")
        else:
            print(f"[ERROR] File not found: {filename}. Please ensure it is in the current directory.")
            return None
    return data


def calculate_spearman_correlation(data):
    """
    Calculate metrics: Spearman rank correlation
    between model-derived features and expert baseline.
    """
    print("\n" + "=" * 60)
    print("Evaluating Spearman Rank Correlation (Ref: Table 6b)")
    print("=" * 60)

    expert_baseline = data['expert'].flatten()

    # 1. Evaluate Long-term trend Tc
    long_term_feat = data['long_term'].flatten()
    if long_term_feat.shape == expert_baseline.shape:
        corr_lt, p_val_lt = stats.spearmanr(long_term_feat, expert_baseline)
        print(f"Feature: Long-term trend Tc")
        print(f"  -> Spearman correlation : {corr_lt:.3f}")
        print(f"  -> P-value              : {'< 0.001' if p_val_lt < 0.001 else f'{p_val_lt:.3f}'}")
    else:
        print("[WARNING] Shape mismatch between Long-term trend and Expert data.")

    print("-" * 40)

    # 2. Evaluate Short-term period Td
    short_term_feat = data['short_term'].flatten()
    if short_term_feat.shape == expert_baseline.shape:
        corr_st, p_val_st = stats.spearmanr(short_term_feat, expert_baseline)
        print(f"Feature: Short-term period Td")
        print(f"  -> Spearman correlation : {corr_st:.3f}")
        print(f"  -> P-value              : {'< 0.001' if p_val_st < 0.001 else f'{p_val_st:.3f}'}")
    else:
        print("[WARNING] Shape mismatch between Short-term period and Expert data.")


def calculate_interval_metrics(data):
    """
    Calculate metrics: IoU, Hit Rate, and Attention ratios.
    Uses the long-term trend as the primary model attention score for demonstration.
    """
    print("\n" + "=" * 60)
    print("Evaluating Interval Alignment & Attention Scores (Ref: Table 6a, 6c)")
    print("=" * 60)

    model_scores = data['long_term'].flatten()
    expert_scores = data['expert'].flatten()

    # Convert expert empirical knowledge into a boolean mask for intervals
    # Assuming values above the mean represent the annotated key intervals
    expert_threshold = np.mean(expert_scores)
    expert_mask = expert_scores > expert_threshold

    if not np.any(expert_mask) or np.all(expert_mask):
        print("[NOTICE] Expert data cannot be binarized into valid intervals. Skipping interval metrics.")
        return

  
    # Metrics: Intersection over Union & Hit Rate
  
    # Binarize model scores to calculate IoU
    model_mask = model_scores > np.mean(model_scores)

    intersection = np.logical_and(expert_mask, model_mask).sum()
    union = np.logical_or(expert_mask, model_mask).sum()
    iou = intersection / union if union > 0 else 0.0

    # Hit Rate calculation (strictly following Footnote *1)
    # "Proportion of the first 50%-time steps of the model Grad-CAM++
    # with the highest score falling into the expert labeling interval."
    total_steps = len(model_scores)
    top_50_percent_count = total_steps // 2

    top_indices = np.argsort(model_scores)[-top_50_percent_count:]
    hits = np.sum(expert_mask[top_indices])
    hit_rate = hits / top_50_percent_count if top_50_percent_count > 0 else 0.0

    print("Segment-level Alignment Metrics:")
    print(f"  -> Intersection over Union (IoU) : {iou:.3f}")
    print(f"  -> Hit Rate                      : {hit_rate * 100:.1f}%")
    print("-" * 40)

   
    # Metrics: Inside vs. Outside Analysis
   
    inside_scores = model_scores[expert_mask == True]
    outside_scores = model_scores[expert_mask == False]

    if len(inside_scores) > 0 and len(outside_scores) > 0:
        mean_in, std_in = np.mean(inside_scores), np.std(inside_scores)
        mean_out, std_out = np.mean(outside_scores), np.std(outside_scores)

        ratio = mean_in / mean_out if mean_out > 0 else float('inf')

        # Independent sample t-test (strictly following Footnote *2)
        # equal_var=False applies Welch's t-test
        t_stat, p_val_ttest = stats.ttest_ind(inside_scores, outside_scores, equal_var=False)

        print("Attention Scores Comparison:")
        print(f"  -> Inside expert intervals : {mean_in:.3f} ± {std_in:.3f}")
        print(f"  -> Outside/Background      : {mean_out:.3f} ± {std_out:.3f}")
        print(f"  -> Ratio                   : ~{ratio:.1f}x")
        print(f"  -> P-value                 : {'< 0.001' if p_val_ttest < 0.001 else f'{p_val_ttest:.3f}'}")
    else:
        print("[NOTICE] Insufficient data to compare inside vs. outside intervals.")


if __name__ == "__main__":
    dataset = load_evaluation_data()

    if dataset is not None:
        calculate_spearman_correlation(dataset)
        calculate_interval_metrics(dataset)
        print("\n[FINISHED] Evaluation complete.\n")
