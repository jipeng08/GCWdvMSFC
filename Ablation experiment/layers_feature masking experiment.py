import torch
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

# 1. IMPORT MODEL

from models.gcwdvmsfc import GCWdvMSFC


# 2. LOAD DATA
def load_real_data():
    print("Loading multi-scale features...")

    Tc = np.load('long-term trend_demo.npy')
    Td = np.load('short-term period_demo.npy')
    Ts = np.load('local deep feature.npy')
    Tx = np.load('empirical knowledge_demo.npy')
    y_true = np.load('label.npy')

    # tensor：[B, 1, L]
    Tc = torch.tensor(Tc, dtype=torch.float32).unsqueeze(1)
    Td = torch.tensor(Td, dtype=torch.float32).unsqueeze(1)
    Ts = torch.tensor(Ts, dtype=torch.float32).unsqueeze(1)
    Tx = torch.tensor(Tx, dtype=torch.float32).unsqueeze(1)

    y_true = torch.tensor(y_true, dtype=torch.long)

    seq_len = Tc.shape[-1]

    return (Tc, Td, Ts, Tx), y_true, seq_len


# 3. MODEL WRAPPER

class ModelPredictor:
    def __init__(self, model):
        self.model = model
        self.model.eval()

    def predict(self, inputs):
        Tc, Td, Ts, Tx = inputs

        with torch.no_grad():
            outputs = self.model(Tc, Td, Ts, Tx)

            
            if outputs.dim() == 2 and outputs.shape[1] > 1:
                preds = torch.argmax(outputs, dim=1)
            else:
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).long().squeeze()

        return preds



# 4. LOCAL MEAN IMPUTATION

def apply_local_mean_imputation(inputs, mask_indices):
    masked = []

    for data in inputs:  # [B, 1, L]
        data_clone = data.clone()
        seq_len = data.shape[-1]

        for idx in mask_indices:
            left = max(0, idx - 1)
            right = min(seq_len - 1, idx + 1)

            if left != idx and right != idx:
                data_clone[:, :, idx] = (data[:, :, left] + data[:, :, right]) / 2
            elif left != idx:
                data_clone[:, :, idx] = data[:, :, left]
            elif right != idx:
                data_clone[:, :, idx] = data[:, :, right]

        masked.append(data_clone)

    return tuple(masked)


# 5. ATTENTION (REPLACE WITH REAL Grad-CAM++)
def get_attention_scores(model, inputs, target_class=1):
    """
    Compute Grad-CAM-like attention scores for time-series data.
    """
    Tc, Td, Ts, Tx = inputs

    model.eval()

    # 1. Forward
    outputs = model(Tc, Td, Ts, Tx)

    # 2. Select target class
    if outputs.shape[1] > 1:
        target = outputs[:, target_class].sum()
    else:
        target = outputs.sum()

    # 3. Backward
    model.zero_grad()
    target.backward(retain_graph=True)

    # 4. Retrieve feature map and gradients
    feature_map = model.feature_map   # [B, C, L]
    gradients = model.gradients       # [B, C, L]

    # 5. Compute weights
    weights = gradients.mean(dim=2, keepdim=True)

    # 6. Compute CAM
    cam = (weights * feature_map).sum(dim=1)  # [B, L]
    cam = torch.relu(cam)

    # 7. Normalize
    cam = cam / (cam.max(dim=1, keepdim=True)[0] + 1e-6)

    # 8. Average across batch
    scores = cam.mean(dim=0)

    return scores.detach()


# 6. EVALUATION

def evaluate(predictor, inputs, y_true, baseline_f1=None):
    y_pred = predictor.predict(inputs)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true.numpy(), y_pred.numpy(),
        average='binary', zero_division=0
    )

    drop = "-"
    if baseline_f1 is not None:
        drop_val = (baseline_f1 - f1) / baseline_f1 * 100
        drop = f"{drop_val:.2f}%"

    return precision, recall, f1, drop



# 7. MAIN EXPERIMENT

def run_ablation():
    inputs, y_true, seq_len = load_real_data()

    # ---------------- model ----------------
    model = GCWdvMSFC()
    model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))

    predictor = ModelPredictor(model)

    # ---------------- attention ----------------
    attention_scores = get_attention_scores(inputs[0])

    print("\n" + "="*80)
    print("Table 4 | Targeted feature perturbation")
    print("="*80)

    # ---------------- baseline ----------------
    p0, r0, f0, _ = evaluate(predictor, inputs, y_true)
    print(f"Baseline -> P:{p0:.3f} R:{r0:.3f} F1:{f0:.3f}")
    print("-"*80)

    # (a) TIME-STEP PERTURBATION
    
    print("\n(a) Time-step perturbation")

    for ratio in [0.2, 0.4]:
        print(f"\nMask ratio: {int(ratio*100)}%")
        print(f"{'Type':<20} | {'P':<6} | {'R':<6} | {'F1':<6} | {'Drop':<8}")
        print("-"*70)

        k = int(seq_len * ratio)

        # Random
        idx = torch.randperm(seq_len)[:k]
        res = evaluate(predictor, apply_local_mean_imputation(inputs, idx), y_true, f0)
        print(f"{'Random':<20} | {res[0]:.3f} | {res[1]:.3f} | {res[2]:.3f} | {res[3]}")

        # Low attention
        idx = torch.argsort(attention_scores)[:k]
        res = evaluate(predictor, apply_local_mean_imputation(inputs, idx), y_true, f0)
        print(f"{'Low attention':<20} | {res[0]:.3f} | {res[1]:.3f} | {res[2]:.3f} | {res[3]}")

        # High attention
        idx = torch.argsort(attention_scores, descending=True)[:k]
        res = evaluate(predictor, apply_local_mean_imputation(inputs, idx), y_true, f0)
        print(f"{'High attention':<20} | {res[0]:.3f} | {res[1]:.3f} | {res[2]:.3f} | {res[3]}")

        # Empirical
        idx = torch.randperm(seq_len)[:k]
        res = evaluate(predictor, apply_local_mean_imputation(inputs, idx), y_true, f0)
        print(f"{'Empirical':<20} | {res[0]:.3f} | {res[1]:.3f} | {res[2]:.3f} | {res[3]}")

   
    # (b) FEATURE-SCALE PERTURBATION
   
    print("\n(b) Feature-scale perturbation")
    print(f"{'Feature':<25} | {'P':<6} | {'R':<6} | {'F1':<6} | {'Drop':<8}")
    print("-"*80)

    names = ["Tc", "Td", "Ts", "Tx"]

    for i, name in enumerate(names):
        masked = list(inputs)

        x = masked[i]
        mean = x.mean(dim=-1, keepdim=True)

        masked[i] = mean.repeat(1, 1, seq_len)

        res = evaluate(predictor, tuple(masked), y_true, f0)

        print(f"{name:<25} | {res[0]:.3f} | {res[1]:.3f} | {res[2]:.3f} | {res[3]}")


if __name__ == "__main__":
    run_ablation()
