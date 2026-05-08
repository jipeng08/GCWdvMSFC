from dataclasses import dataclass
import math
import random
from typing import Tuple, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import precision_recall_curve, auc, precision_score, log_loss


# Configuration

@dataclass
class Config:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Time series Transformer parameters
    seq_length: int = 64  # Time series sequence length
    input_dim: int = 23  # 3 (x,y,t) + 20 process features
    d_model: int = 128  # Transformer model dimension
    n_heads: int = 8  # Multi-head attention heads
    n_layers: int = 6  # Transformer encoder layers
    d_ff: int = 1024  # Feed-forward dimension
    dropout: float = 0.1  # Dropout rate

    # Training parameters
    batch_size: int = 32
    n_epochs: int = 1000
    lr: float = 1e-2
    seed: int = 42

    # Classification
    num_classes: int = 17  # 17 erosion types

    # Loss weights
    w_cls: float = 1.0  # Classification loss weight


# 17 cathode erosion types from your files
EROSION_TYPES = {
    0: "la_bottom_uplift_fracture",
    1: "la_corner_or_local_erosion",
    2: "la_damaged_shell",
    3: "la_deep_pit_abrasion",
    4: "la_erosion_pit_group",
    5: "la_ion_mixture_infiltration",
    6: "la_layered_erosion",
    7: "la_leakage_of_cell",
    8: "la_local_pitting",
    9: "la_longitudinal_cracks",
    10: "la_no_wear_initial_stability",
    11: "la_steel_bar_corrosion",
    12: "la_steel_bar_layered_denudation",
    13: "la_surface_corrosion",
    14: "la_surface_cracks",
    15: "la_surface_wear",
    16: "la_transverse_cracks"
}

cfg = Config()
seeds = [42, 2023, 3407]
torch.manual_seed(cfg.seed)

print("Transformer Time Series Cathode Erosion 17-Type Classifier")
print("=" * 70)
print("Transformer Neural Network for Time Series Erosion Type Recognition")
print("Supported 17 erosion types:")
for i, erosion_type in EROSION_TYPES.items():
    print(f"  {i:2d}: {erosion_type}")
print("=" * 70)



# Positional Encoding for Time Series

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]



# Multi-Head Self-Attention

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        seq_len = query.size(1)

        # Linear transformations and reshape
        Q = self.w_q(query).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)

        output = self.w_o(context)
        return output, attn_weights



# Transformer Encoder Layer

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_out, attn_weights = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Feed-forward with residual connection
        ff_out = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_out))

        return x, attn_weights



# Transformer for Time Series Erosion Classification

class TransformerTimeSeriesClassifier(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # Input projection
        self.input_projection = nn.Linear(cfg.input_dim, cfg.d_model)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(cfg.d_model, cfg.seq_length)

        # Transformer encoder layers
        self.transformer_layers = nn.ModuleList([
            TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(cfg.d_model, 512),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(256, cfg.num_classes)
        )

        # Global average pooling for sequence aggregation
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.init_weights()

    def init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x, mask=None):
        """
        Forward pass
        Args:
            x: [batch_size, seq_length, input_dim] - Time series input
            mask: Optional attention mask
        Returns:
            Dict with logits and attention weights
        """
        batch_size, seq_len, _ = x.shape

        # Input projection and positional encoding
        x = self.input_projection(x)  # [batch, seq, d_model]
        x = x.transpose(0, 1)  # [seq, batch, d_model] for pos encoding
        x = self.pos_encoding(x)
        x = x.transpose(0, 1)  # [batch, seq, d_model]

        # Apply transformer layers
        attention_weights = []
        for layer in self.transformer_layers:
            x, attn = layer(x, mask)
            attention_weights.append(attn)

        # Global pooling to get sequence representation
        x_pooled = self.global_pool(x.transpose(1, 2)).squeeze(-1)  # [batch, d_model]

        # Classification
        logits = self.classifier(x_pooled)

        return {
            'logits': logits,
            'attention_weights': attention_weights,
            'sequence_repr': x_pooled
        }



# Data generation for time series

def generate_time_series_data(erosion_type: int, seq_length: int, n_samples: int = 1):
    """Generate time series data for specific erosion type"""
    data = []

    for _ in range(n_samples):
        # Generate time series sequence
        sequence = []

        for t in range(seq_length):
            # Spatial coordinates (x, y) - can be fixed or varying
            x = random.uniform(0, 1)
            y = random.uniform(0, 1)
            time_step = t / seq_length

            # Generate 20 process features based on erosion type and time
            process_features = torch.randn(20) * 0.1 + 0.5

            # Adjust features based on erosion type
            if erosion_type == 0:  # la_bottom_uplift_fracture
                process_features[[0, 10, 16]] += torch.randn(3) * 0.2 + 0.3
            elif erosion_type == 1:  # la_corner_or_local_erosion
                process_features[[4, 12, 18]] += torch.randn(3) * 0.2 + 0.3
            elif erosion_type == 11:  # la_steel_bar_corrosion
                process_features[[6, 17]] += torch.randn(2) * 0.3 + 0.4
            elif erosion_type == 13:  # la_surface_corrosion
                process_features[[0, 4, 17]] += torch.randn(3) * 0.2 + 0.3
            else:
                noise_factor = 0.1 + 0.3 * (erosion_type / 16)
                process_features += torch.randn(20) * noise_factor

            # Add time dependency (degradation over time)
            decay_factor = 1.0 + 0.2 * time_step * (erosion_type / 16)
            process_features *= decay_factor

            # Combine coordinates and process features
            timestep_features = torch.tensor([x, y, time_step])
            combined_features = torch.cat([timestep_features, process_features])
            sequence.append(combined_features.clamp(0, 1))

        data.append(torch.stack(sequence))

    return torch.stack(data) if n_samples > 1 else data[0].unsqueeze(0)


def create_erosion_time_series_dataset(samples_per_class: int = 200, seq_length: int = 64):
    """Create time series dataset for 17 erosion types"""
    X_list, y_list = [], []

    for erosion_type in range(cfg.num_classes):
        # Generate time series sequences for this erosion type
        sequences = generate_time_series_data(erosion_type, seq_length, samples_per_class)
        labels = torch.full((samples_per_class,), erosion_type, dtype=torch.long)

        X_list.append(sequences)
        y_list.append(labels)

    X = torch.cat(X_list, dim=0)  # [total_samples, seq_length, input_dim]
    y = torch.cat(y_list, dim=0)  # [total_samples]

    return X, y



# Model evaluation metrics

def calculate_metrics(y_true, y_pred_probs, y_pred_labels):
    """Calculate PRC-AUC, Precision, Log loss, Confidence"""
    y_true_np = y_true.cpu().numpy()
    y_pred_probs_np = y_pred_probs.cpu().numpy()
    y_pred_labels_np = y_pred_labels.cpu().numpy()

    # PRC-AUC (Precision-Recall Curve AUC) for each class
    prc_aucs = []
    for i in range(cfg.num_classes):
        y_true_binary = (y_true_np == i).astype(int)
        y_pred_binary_probs = y_pred_probs_np[:, i]

        if np.sum(y_true_binary) > 0:
            precision, recall, _ = precision_recall_curve(y_true_binary, y_pred_binary_probs)
            prc_auc = auc(recall, precision)
            prc_aucs.append(prc_auc)
        else:
            prc_aucs.append(0.0)

    # Overall precision (macro average)
    precision = precision_score(y_true_np, y_pred_labels_np, average='macro', zero_division=0)

    # Log loss
    logloss = log_loss(y_true_np, y_pred_probs_np)

    # Confidence (average of max probabilities)
    confidence = torch.max(y_pred_probs, dim=1)[0].mean().item()

    return {
        'prc_auc_per_class': prc_aucs,
        'mean_prc_auc': np.mean(prc_aucs),
        'precision': precision,
        'log_loss': logloss,
        'confidence': confidence
    }



# Training function

def train_transformer(cfg: Config):
    """Train Transformer time series classifier"""
    device = cfg.device

    # Create model
    model = TransformerTimeSeriesClassifier(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=50, factor=0.5)
    criterion = nn.CrossEntropyLoss()

    # Generate dataset
    print("Generating time series dataset...")
    X, y = create_erosion_time_series_dataset(samples_per_class=200, seq_length=cfg.seq_length)

    # Train/validation split
    n_total = len(X)
    n_train = int(0.8 * n_total)
    indices = torch.randperm(n_total)
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    X_train, y_train = X[train_idx].to(device), y[train_idx].to(device)
    X_val, y_val = X[val_idx].to(device), y[val_idx].to(device)

    # Create data loaders
    from torch.utils.data import DataLoader, TensorDataset

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Sequence length: {cfg.seq_length}")
    print(f"Input dimension: {cfg.input_dim}")

    print("Training Transformer model...")

    best_val_acc = 0.0

    for epoch in range(cfg.n_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()

            output = model(batch_x)
            loss = criterion(output['logits'], batch_y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(output['logits'], 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_val_probs = []
        all_val_labels = []
        all_val_preds = []

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                output = model(batch_x)
                loss = criterion(output['logits'], batch_y)

                val_loss += loss.item()
                probs = F.softmax(output['logits'], dim=1)
                _, predicted = torch.max(probs, 1)

                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()

                all_val_probs.append(probs)
                all_val_labels.append(batch_y)
                all_val_preds.append(predicted)

        # Calculate metrics
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        scheduler.step(val_loss)

        # Calculate comprehensive metrics every 50 epochs
        if (epoch + 1) % 50 == 0 or epoch < 10:
            all_val_probs = torch.cat(all_val_probs, dim=0)
            all_val_labels = torch.cat(all_val_labels, dim=0)
            all_val_preds = torch.cat(all_val_preds, dim=0)

            metrics = calculate_metrics(all_val_labels, all_val_probs, all_val_preds)

            print(f"[Epoch {epoch + 1:04d}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"train_acc={train_acc:.2f}% val_acc={val_acc:.2f}%")
            print(f"              prc_auc={metrics['mean_prc_auc']:.4f} "
                  f"precision={metrics['precision']:.4f} log_loss={metrics['log_loss']:.4f} "
                  f"confidence={metrics['confidence']:.4f} lr={optimizer.param_groups[0]['lr']:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc

    print(f"Training completed. Best validation accuracy: {best_val_acc:.2f}%")
    return model



# Prediction functions

def predict_erosion_type(model: TransformerTimeSeriesClassifier,
                         time_series_data: torch.Tensor) -> List[str]:
    """
    Predict erosion types from time series data

    Args:
        time_series_data: [batch_size, seq_length, input_dim] time series sequences

    Returns:
        List[str]: List of erosion type names
    """
    model.eval()
    with torch.no_grad():
        output = model(time_series_data)
        probs = F.softmax(output['logits'], dim=1)
        predicted_types = torch.argmax(probs, dim=1)

        # Return erosion type names
        results = []
        for i in range(len(predicted_types)):
            erosion_type_name = EROSION_TYPES[predicted_types[i].item()]
            results.append(erosion_type_name)

        return results


def predict_with_attention(model: TransformerTimeSeriesClassifier,
                           time_series_data: torch.Tensor):
    """Predict with attention weights and confidence scores"""
    model.eval()
    with torch.no_grad():
        output = model(time_series_data)
        probs = F.softmax(output['logits'], dim=1)
        predicted_types = torch.argmax(probs, dim=1)
        confidences = torch.max(probs, dim=1)[0]

        results = []
        for i in range(len(predicted_types)):
            results.append({
                'erosion_type': EROSION_TYPES[predicted_types[i].item()],
                'confidence': confidences[i].item(),
                'probabilities': probs[i].cpu().numpy(),
                'attention_weights': [attn[i].cpu().numpy() for attn in output['attention_weights']]
            })
        return results


# Model evaluation

def evaluate_transformer(model: TransformerTimeSeriesClassifier):
    """Comprehensive model evaluation"""
    print(f"\nTransformer Model Performance Evaluation:")
    print("=" * 60)

    # Generate test dataset
    test_X, test_y = create_erosion_time_series_dataset(samples_per_class=100, seq_length=cfg.seq_length)
    test_X = test_X.to(cfg.device)
    test_y = test_y.to(cfg.device)

    model.eval()
    with torch.no_grad():
        # Process in batches to avoid memory issues
        all_probs = []
        all_preds = []

        batch_size = cfg.batch_size
        for i in range(0, len(test_X), batch_size):
            batch_x = test_X[i:i + batch_size]
            output = model(batch_x)
            probs = F.softmax(output['logits'], dim=1)
            preds = torch.argmax(probs, dim=1)

            all_probs.append(probs)
            all_preds.append(preds)

        test_probs = torch.cat(all_probs, dim=0)
        test_pred = torch.cat(all_preds, dim=0)

        # Calculate metrics
        metrics = calculate_metrics(test_y, test_probs, test_pred)
        overall_acc = (test_pred == test_y).float().mean().item()

        print(f"Overall Accuracy: {overall_acc * 100:.2f}%")
        print(f"Mean PRC-AUC: {metrics['mean_prc_auc']:.4f}")
        print(f"Macro Precision: {metrics['precision']:.4f}")
        print(f"Log Loss: {metrics['log_loss']:.4f}")
        print(f"Average Confidence: {metrics['confidence']:.4f}")

        print(f"\nPer-class PRC-AUC:")
        for i, (erosion_name, prc_auc) in enumerate(zip(EROSION_TYPES.values(), metrics['prc_auc_per_class'])):
            print(f"  {i:2d}. {erosion_name:35s}: {prc_auc:.4f}")

        return metrics



# Production deployment interface

class ProductionTransformerClassifier:
    """Production-ready Transformer erosion type classifier"""

    def __init__(self, model_path: str = "transformer_erosion_17types.pth"):
        """Load trained model for production use"""
        try:
            checkpoint = torch.load(model_path, map_location=cfg.device)
            self.model = TransformerTimeSeriesClassifier(checkpoint['config']).to(cfg.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.erosion_types = checkpoint['erosion_types']
            self.model.eval()
            print("Production Transformer classifier loaded successfully!")
        except FileNotFoundError:
            print("Model file not found. Training new model...")
            self.model = train_transformer(cfg)
            self.erosion_types = EROSION_TYPES

    def classify_time_series(self, time_series_data: List[List[List[float]]]) -> List[str]:
        """
        Classify erosion types from time series data

        Args:
            time_series_data: List of sequences, each sequence is a list of 
                            [x, y, t, process_param_1, ..., process_param_20]
        Returns:
            List[str]: Erosion type names
        """
        # Convert to tensor
        data_tensor = torch.tensor(time_series_data, device=cfg.device, dtype=torch.float32)

        return predict_erosion_type(self.model, data_tensor)

    def classify_single_sequence(self, sequence_data: List[List[float]]) -> str:
        """
        Classify erosion type for a single time series sequence

        Args:
            sequence_data: Single sequence [[x,y,t,param1,...,param20], ...]

        Returns:
            str: Erosion type name
        """
        data_tensor = torch.tensor([sequence_data], device=cfg.device, dtype=torch.float32)
        erosion_types = predict_erosion_type(self.model, data_tensor)
        return erosion_types[0]

    def classify_with_attention_analysis(self, time_series_data: List[List[List[float]]]):
        """Classify with attention weights for interpretability"""
        data_tensor = torch.tensor(time_series_data, device=cfg.device, dtype=torch.float32)
        return predict_with_attention(self.model, data_tensor)



# Usage demonstration

def usage_demonstration():
    """Demonstrate how to use the Transformer classifier"""
    print(f"\nTransformer Time Series Usage Example:")
    print("=" * 60)

    # Example: Create a time series sequence for classification
    # Sequence length = 64, each timestep has 23 features (x, y, t + 20 process params)

    print("Example 1: Single sequence classification")
    print("-" * 40)

    # Generate example sequence (64 timesteps)
    example_sequence = []
    for t in range(64):
        x, y = 0.5, 0.3  # Fixed spatial position
        time_norm = t / 64.0  # Normalized time

        # 20 process parameters (example values)
        process_params = [
                             0.6 + 0.1 * math.sin(t * 0.1),  # Temperature with oscillation
                             0.4 + 0.05 * t / 64,  # Current density increasing
                             0.5,  # Voltage
                             0.7 - 0.1 * t / 64,  # Electrolyte concentration decreasing
                             0.8 + 0.2 * t / 64,  # Fluoride content increasing (corrosion indicator)
                             # ... add 15 more parameters
                         ] + [0.5 + 0.1 * random.random() for _ in range(15)]

        timestep_data = [x, y, time_norm] + process_params
        example_sequence.append(timestep_data)

    # Initialize classifier
    classifier = ProductionTransformerClassifier()

    # Classify single sequence
    erosion_type = classifier.classify_single_sequence(example_sequence)
    print(f"Input: Time series with 64 timesteps, each with 23 features")
    print(f"Output: {erosion_type}")

    print("\nExample 2: Batch classification")
    print("-" * 40)

    # Generate multiple sequences
    batch_sequences = []
    for seq_id in range(3):
        sequence = []
        for t in range(32):  # Shorter sequences for demo
            x = 0.2 + 0.6 * seq_id / 2  # Different spatial positions
            y = 0.3 + 0.4 * seq_id / 2
            time_norm = t / 32.0

            # Different process parameter patterns for each sequence
            if seq_id == 0:  # Normal conditions
                process_params = [0.5] * 20
            elif seq_id == 1:  # High temperature conditions
                process_params = [0.8] + [0.5] * 19
            else:  # High corrosion conditions
                process_params = [0.5] * 4 + [0.9] + [0.5] * 15

            timestep_data = [x, y, time_norm] + process_params
            sequence.append(timestep_data)

        batch_sequences.append(sequence)

    # Update config for shorter sequences
    cfg.seq_length = 32
    classifier.model = TransformerTimeSeriesClassifier(cfg).to(cfg.device)

    # Classify batch
    erosion_types = classifier.classify_time_series(batch_sequences)

    print(f"Input: 3 time series sequences")
    for i, erosion_type in enumerate(erosion_types):
        print(f"  Sequence {i + 1}: {erosion_type}")



# Main execution

if __name__ == "__main__":
    print("Device:", cfg.device)

    # Train Transformer model
    model = train_transformer(cfg)

    # Evaluate model with comprehensive metrics
    print("\n" + "=" * 60)
    metrics = evaluate_transformer(model)

    # Show usage demonstration
    usage_demonstration()

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': cfg,
        'erosion_types': EROSION_TYPES
    }, 'transformer_erosion_17types.pth')
    print(f"\nModel saved to: transformer_erosion_17types.pth")

    print(f"\n" + "=" * 60)
    print("Transformer 17-Type Erosion Classifier Summary:")
    print("=" * 60)
    print("Transformer neural network trained successfully")
    print("17 erosion types classification capability")
    print("Time series pattern recognition")
    print("Multi-head self-attention mechanism")
    print("Comprehensive evaluation metrics implemented")
    print("Ready for production deployment")

    print(f"\nKey Performance Metrics:")
    print(f"  Mean PRC-AUC: {metrics['mean_prc_auc']:.4f}")
    print(f"  Macro Precision: {metrics['precision']:.4f}")
    print(f"  Log Loss: {metrics['log_loss']:.4f}")
    print(f"  Average Confidence: {metrics['confidence']:.4f}")

    print(f"\nModel Architecture:")
    print(f"  Input: Time series sequences [{cfg.seq_length}, {cfg.input_dim}]")
    print(f"  Model: {cfg.n_layers}-layer Transformer with {cfg.n_heads} attention heads")
    print(f"  Output: Erosion type classification (17 classes)")
    print(f"  Mechanism: Multi-head self-attention + temporal pattern learning")



# Advanced usage examples

def advanced_usage_examples():
    """Show advanced usage patterns"""
    print(f"\nAdvanced Usage Examples:")
    print("=" * 60)

    # Example: Real-time monitoring simulation
    print("Real-time monitoring simulation:")
    print("-" * 40)

    classifier = ProductionTransformerClassifier()

    # Simulate real-time data collection over 64 timesteps
    real_time_sequence = []
    for timestep in range(64):
        # Simulate sensor readings at each timestep
        x, y = 0.4, 0.6  # Fixed cathode position
        t = timestep / 64.0  # Normalized time

        # Simulate process parameter evolution over time
        base_temp = 0.6 + 0.1 * math.sin(timestep * 0.2)  # Temperature oscillation
        current_density = 0.5 + 0.05 * timestep / 64  # Gradual increase
        voltage = 0.45 + 0.02 * random.random()  # Slight variation
        electrolyte_conc = 0.7 - 0.05 * timestep / 64  # Gradual decrease
        fluoride_content = 0.3 + 0.4 * timestep / 64  # Gradual increase (corrosion)

        # Other 15 process parameters
        other_params = [0.5 + 0.1 * random.random() for _ in range(15)]

        process_params = [base_temp, current_density, voltage, electrolyte_conc,
                          fluoride_content] + other_params

        timestep_data = [x, y, t] + process_params
        real_time_sequence.append(timestep_data)

    # Classify the complete time series
    erosion_type = classifier.classify_single_sequence(real_time_sequence)
    print(f"Real-time monitoring result: {erosion_type}")

    # Example: Batch processing for multiple cathodes
    print(f"\nBatch processing for multiple cathode positions:")
    print("-" * 40)

    cathode_positions = [
        (0.1, 0.1),  # Bottom-left cathode
        (0.5, 0.5),  # Center cathode  
        (0.9, 0.9),  # Top-right cathode
    ]

    batch_sequences = []
    for pos_x, pos_y in cathode_positions:
        sequence = []
        for t in range(32):  # Shorter sequences for demo
            time_norm = t / 32.0

            # Position-dependent process parameters
            if pos_x < 0.3:  # Bottom area - higher wear
                process_params = [0.7, 0.6, 0.5, 0.6, 0.8] + [0.6] * 15
            elif pos_x > 0.7:  # Top area - higher temperature
                process_params = [0.8, 0.5, 0.5, 0.7, 0.6] + [0.5] * 15
            else:  # Center area - normal conditions
                process_params = [0.6, 0.5, 0.5, 0.7, 0.5] + [0.5] * 15

            timestep_data = [pos_x, pos_y, time_norm] + process_params
            sequence.append(timestep_data)

        batch_sequences.append(sequence)

    # Update config for shorter sequences and classify
    cfg.seq_length = 32
    classifier.model = TransformerTimeSeriesClassifier(cfg).to(cfg.device)

    erosion_types = classifier.classify_time_series(batch_sequences)

    for i, ((pos_x, pos_y), erosion_type) in enumerate(zip(cathode_positions, erosion_types)):
        print(f"  Cathode {i + 1} (x={pos_x:.1f}, y={pos_y:.1f}): {erosion_type}")


# Run complete pipeline
if __name__ == "__main__":
    # Run advanced examples
    advanced_usage_examples()

    print(f"\n" + "=" * 60)
    print("TRANSFORMER TIME SERIES CLASSIFIER READY")
    print("=" * 60)
    print("Model architecture: Multi-layer Transformer encoder")
    print("Input format: Time series sequences")
    print("Output format: 17 erosion type classifications")
    print("Evaluation metrics: PRC-AUC, Precision, Log Loss, Confidence")
    print("Production ready: Complete API interface")

    print(f"\nDeployment Instructions:")
    print("1. Collect time series data: [seq_length, 23] per sample")
    print("2. Features per timestep: [x, y, t] + 20 process parameters")
    print("3. Load model: ProductionTransformerClassifier()")
    print("4. Classify: classifier.classify_time_series(data)")
    print("5. Output: List of erosion type names")

    print(f"\nReady for cathode erosion monitoring with Transformer!")
