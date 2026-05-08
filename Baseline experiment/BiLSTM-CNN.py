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

    # BiLSTM-CNN parameters
    seq_length: int = 64  # Time series sequence length
    input_dim: int = 23  # 3 (x,y,t) + 20 process features

    # LSTM parameters
    lstm_hidden_size: int = 256  # LSTM hidden dimension
    lstm_num_layers: int = 2  # Number of LSTM layers
    lstm_dropout: float = 0.2  # LSTM dropout

    # CNN parameters
    cnn_channels: List[int] = None  # [64, 128, 256]
    kernel_sizes: List[int] = None  # [3, 5, 7]
    cnn_dropout: float = 0.3  # CNN dropout

    # Classification parameters
    fc_hidden_size: int = 256  # Fully connected layer size
    dropout: float = 0.4  # Final dropout

    # Training parameters
    batch_size: int = 32
    n_epochs: int = 1000
    lr: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 42

    # Classification
    num_classes: int = 17  # 17 wear types

    def __post_init__(self):
        if self.cnn_channels is None:
            self.cnn_channels = [64, 128, 256]
        if self.kernel_sizes is None:
            self.kernel_sizes = [3, 5, 7]


# 17 cathode wear types from your files
WEAR_TYPES = {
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
random.seed(cfg.seed)
torch.manual_seed(cfg.seed)

print("BiLSTM-CNN Cathode Wear 17-Type Classifier")
print("=" * 65)
print("Bidirectional LSTM + CNN for Time Series Wear Type Recognition")
print("Supported 17 wear types:")


class WEAR_type:
for i, wear_type in WEAR_TYPES.items():
    print(f"  {i:2d}: {WEAR_type}")
print("=" * 65)



# Bidirectional LSTM Module

class BiLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float = 0.2):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_length, input_size]
        Returns:
            output: [batch_size, seq_length, hidden_size * 2]
            (h_n, c_n): Final hidden states
        """
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Apply dropout
        lstm_out = self.dropout(lstm_out)

        return lstm_out, (h_n, c_n)



# Multi-scale CNN Module

class MultiScaleCNN(nn.Module):
    def __init__(self, input_channels: int, output_channels: List[int],
                 kernel_sizes: List[int], dropout: float = 0.3):
        super().__init__()

        self.convs = nn.ModuleList()

        # Create multiple CNN branches with different kernel sizes
        for i, (out_ch, kernel_size) in enumerate(zip(output_channels, kernel_sizes)):
            conv_branch = nn.Sequential(
                nn.Conv1d(input_channels, out_ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.Dropout(dropout),

                nn.Conv1d(out_ch, out_ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.Dropout(dropout),

                nn.AdaptiveMaxPool1d(1)  # Global max pooling
            )
            self.convs.append(conv_branch)

        self.total_out_channels = sum(output_channels)

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_length, features] -> need to transpose for Conv1d
        Returns:
            output: [batch_size, total_out_channels]
        """
        # Transpose for Conv1d: [batch, seq_length, features] -> [batch, features, seq_length]
        x = x.transpose(1, 2)

        conv_outputs = []
        for conv in self.convs:
            conv_out = conv(x)  # [batch, out_channels, 1]
            conv_out = conv_out.squeeze(-1)  # [batch, out_channels]
            conv_outputs.append(conv_out)

        # Concatenate all branches
        output = torch.cat(conv_outputs, dim=1)  # [batch, total_out_channels]

        return output



# Attention Mechanism for Feature Fusion

class AttentionFusion(nn.Module):
    def __init__(self, lstm_feature_dim: int, cnn_feature_dim: int):
        super().__init__()

        self.lstm_attention = nn.Sequential(
            nn.Linear(lstm_feature_dim, lstm_feature_dim // 2),
            nn.ReLU(),
            nn.Linear(lstm_feature_dim // 2, 1),
            nn.Sigmoid()
        )

        self.cnn_attention = nn.Sequential(
            nn.Linear(cnn_feature_dim, cnn_feature_dim // 2),
            nn.ReLU(),
            nn.Linear(cnn_feature_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, lstm_features, cnn_features):
        """
        Args:
            lstm_features: [batch_size, lstm_feature_dim]
            cnn_features: [batch_size, cnn_feature_dim]
        Returns:
            fused_features: [batch_size, lstm_feature_dim + cnn_feature_dim]
        """
        lstm_weight = self.lstm_attention(lstm_features)
        cnn_weight = self.cnn_attention(cnn_features)

        # Apply attention weights
        weighted_lstm = lstm_features * lstm_weight
        weighted_cnn = cnn_features * cnn_weight

        # Concatenate weighted features
        fused_features = torch.cat([weighted_lstm, weighted_cnn], dim=1)

        return fused_features



# BiLSTM-CNN Wear Classification Model

class BiLSTMCNNClassifier(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # Bidirectional LSTM for temporal feature extraction
        self.bilstm = BiLSTM(
            input_size=cfg.input_dim,
            hidden_size=cfg.lstm_hidden_size,
            num_layers=cfg.lstm_num_layers,
            dropout=cfg.lstm_dropout
        )

        # Multi-scale CNN for local pattern extraction
        lstm_output_dim = cfg.lstm_hidden_size * 2  # Bidirectional
        self.multicnn = MultiScaleCNN(
            input_channels=lstm_output_dim,
            output_channels=cfg.cnn_channels,
            kernel_sizes=cfg.kernel_sizes,
            dropout=cfg.cnn_dropout
        )

        # Feature dimensions
        lstm_feature_dim = lstm_output_dim  # For final LSTM state
        cnn_feature_dim = sum(cfg.cnn_channels)

        # Attention-based feature fusion
        self.attention_fusion = AttentionFusion(lstm_feature_dim, cnn_feature_dim)

        # Classification head
        total_feature_dim = lstm_feature_dim + cnn_feature_dim
        self.classifier = nn.Sequential(
            nn.Linear(total_feature_dim, cfg.fc_hidden_size),
            nn.BatchNorm1d(cfg.fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),

            nn.Linear(cfg.fc_hidden_size, cfg.fc_hidden_size // 2),
            nn.BatchNorm1d(cfg.fc_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),

            nn.Linear(cfg.fc_hidden_size // 2, cfg.num_classes)
        )

        self.init_weights()

    def init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)

    def forward(self, x):
        """
        Forward pass
        Args:
            x: [batch_size, seq_length, input_dim] - Time series input
        Returns:
            Dict with logits and intermediate features
        """
        batch_size, seq_len, _ = x.shape

        # BiLSTM for temporal feature extraction
        lstm_out, (h_n, c_n) = self.bilstm(x)  # [batch, seq, hidden*2]

        # Extract final LSTM features (last hidden states from both directions)
        # h_n: [num_layers*2, batch, hidden] -> [batch, hidden*2]
        final_lstm_features = torch.cat([h_n[-2], h_n[-1]], dim=1)  # Last layer, both directions

        # Multi-scale CNN for local pattern extraction
        cnn_features = self.multicnn(lstm_out)  # [batch, total_cnn_channels]

        # Attention-based feature fusion
        fused_features = self.attention_fusion(final_lstm_features, cnn_features)

        # Classification
        logits = self.classifier(fused_features)

        return {
            'logits': logits,
            'lstm_features': final_lstm_features,
            'cnn_features': cnn_features,
            'fused_features': fused_features
        }


# Data generation for time series

def generate_time_series_data(wear_type: int, seq_length: int, n_samples: int = 1):
    """Generate time series data for specific wear type"""
    data = []

    for _ in range(n_samples):
        # Generate time series sequence
        sequence = []

        # Base parameters for different wear types
        base_patterns = {
            0: [0.7, 0.6, 0.5, 0.4, 0.3],  # bottom_uplift_fracture - high stress
            1: [0.6, 0.7, 0.5, 0.8, 0.4],  # corner_local_erosion - localized
            11: [0.8, 0.5, 0.6, 0.7, 0.9],  # steel_bar_corrosion - high corrosion
            13: [0.7, 0.4, 0.5, 0.9, 0.8],  # surface_corrosion - surface effects
        }

        base_pattern = base_patterns.get(wear_type, [0.5] * 5)

        for t in range(seq_length):
            # Spatial coordinates
            x = random.uniform(0, 1)
            y = random.uniform(0, 1)
            time_step = t / seq_length

            # Generate 20 process features with temporal evolution
            process_features = torch.randn(20) * 0.1 + 0.5

            # Apply wear type specific patterns
            if wear_type == 0:  # la_bottom_uplift_fracture
                process_features[[0, 10, 16]] += torch.tensor(base_pattern[:3]) * (1 + 0.5 * time_step)
            elif wear_type == 1:  # la_corner_or_local_erosion
                process_features[[4, 12, 18]] += torch.tensor(base_pattern[:3]) * (1 + 0.3 * math.sin(t * 0.5))
            elif wear_type == 11:  # la_steel_bar_corrosion
                process_features[[6, 17]] += torch.tensor(base_pattern[:2]) * (1 + 0.8 * time_step)
            elif wear_type == 13:  # la_surface_corrosion
                process_features[[0, 4, 17]] += torch.tensor(base_pattern[:3]) * (1 + 0.6 * time_step)
            else:
                # Generic pattern with noise
                noise_factor = 0.1 + 0.4 * (wear_type / 16) * (1 + 0.2 * time_step)
                process_features += torch.randn(20) * noise_factor

            # Add temporal dependencies
            if t > 0:
                decay_factor = 0.9 + 0.1 * (wear_type / 16)
                process_features *= decay_factor

            # Combine coordinates and process features
            timestep_features = torch.tensor([x, y, time_step])
            combined_features = torch.cat([timestep_features, process_features])
            sequence.append(combined_features.clamp(0, 1))

        data.append(torch.stack(sequence))

    return torch.stack(data) if n_samples > 1 else data[0].unsqueeze(0)


def create_wear_time_series_dataset(samples_per_class: int = 200, seq_length: int = 64):
    """Create time series dataset for 17 wear types"""
    X_list, y_list = [], []

    print(f"Generating dataset: {samples_per_class} samples per class...")

    for wear_type in range(cfg.num_classes):
        # Generate time series sequences for this wear type
        sequences = generate_time_series_data(wear_type, seq_length, samples_per_class)
        labels = torch.full((samples_per_class,), wear_type, dtype=torch.long)

        X_list.append(sequences)
        y_list.append(labels)

        if (wear_type + 1) % 5 == 0:
            print(f"Generated data for {wear_type + 1}/17 wear types...")

    X = torch.cat(X_list, dim=0)  # [total_samples, seq_length, input_dim]
    y = torch.cat(y_list, dim=0)  # [total_samples]

    print(f"Dataset created: {X.shape[0]} samples, {X.shape[1]} timesteps, {X.shape[2]} features")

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

def train_bilstm_cnn(cfg: Config):
    """Train BiLSTM-CNN classifier"""
    device = cfg.device

    # Create model
    model = BiLSTMCNNClassifier(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=30, factor=0.7, verbose=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing for better generalization

    # Generate dataset
    print("Generating BiLSTM-CNN time series dataset...")
    X, y = create_wear_time_series_dataset(samples_per_class=250, seq_length=cfg.seq_length)

    # Train/validation/test split
    n_total = len(X)
    n_train = int(0.7 * n_total)
    n_val = int(0.15 * n_total)

    indices = torch.randperm(n_total)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    X_train, y_train = X[train_idx].to(device), y[train_idx].to(device)
    X_val, y_val = X[val_idx].to(device), y[val_idx].to(device)
    X_test, y_test = X[test_idx].to(device), y[test_idx].to(device)

    # Create data loaders
    from torch.utils.data import DataLoader, TensorDataset

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Sequence length: {cfg.seq_length}")
    print(f"Input dimension: {cfg.input_dim}")
    print(f"LSTM hidden size: {cfg.lstm_hidden_size}")
    print(f"CNN channels: {cfg.cnn_channels}")

    print("Training BiLSTM-CNN model...")

    best_val_acc = 0.0
    patience_counter = 0
    max_patience = 100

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
            # Gradient clipping for LSTM stability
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

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_bilstm_cnn_model.pth')
        else:
            patience_counter += 1

        # Calculate comprehensive metrics every 25 epochs
        if (epoch + 1) % 25 == 0 or epoch < 10:
            all_val_probs = torch.cat(all_val_probs, dim=0)
            all_val_labels = torch.cat(all_val_labels, dim=0)
            all_val_preds = torch.cat(all_val_preds, dim=0)

            metrics = calculate_metrics(all_val_labels, all_val_probs, all_val_preds)

            print(f"[Epoch {epoch + 1:04d}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"train_acc={train_acc:.2f}% val_acc={val_acc:.2f}%")
            print(f"              prc_auc={metrics['mean_prc_auc']:.4f} "
                  f"precision={metrics['precision']:.4f} log_loss={metrics['log_loss']:.4f} "
                  f"confidence={metrics['confidence']:.4f} lr={optimizer.param_groups[0]['lr']:.6f}")

        # Early stopping check
        if patience_counter >= max_patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    # Load best model
    model.load_state_dict(torch.load('best_bilstm_cnn_model.pth'))

    print(f"Training completed. Best validation accuracy: {best_val_acc:.2f}%")
    return model, X_test, y_test



# Prediction functions

def predict_wear_type(model: BiLSTMCNNClassifier,
                         time_series_data: torch.Tensor) -> List[str]:
    """
    Predict wear types from time series data

    Args:
        time_series_data: [batch_size, seq_length, input_dim] time series sequences

    Returns:
        List[str]: List of wear type names
    """
    model.eval()
    with torch.no_grad():
        output = model(time_series_data)
        probs = F.softmax(output['logits'], dim=1)
        predicted_types = torch.argmax(probs, dim=1)

        # Return wear type names
        results = []
        for i in range(len(predicted_types)):
            wear_type_name = WEAR_TYPES[predicted_types[i].item()]
            results.append(wear_type_name)

        return results


def predict_with_features(model: BiLSTMCNNClassifier,
                          time_series_data: torch.Tensor):
    """Predict with feature analysis and confidence scores"""
    model.eval()
    with torch.no_grad():
        output = model(time_series_data)
        probs = F.softmax(output['logits'], dim=1)
        predicted_types = torch.argmax(probs, dim=1)
        confidences = torch.max(probs, dim=1)[0]

        results = []
        for i in range(len(predicted_types)):
            results.append({
                'wear_type': WEAR_TYPES[predicted_types[i].item()],
                'confidence': confidences[i].item(),
                'probabilities': probs[i].cpu().numpy(),
                'lstm_features': output['lstm_features'][i].cpu().numpy(),
                'cnn_features': output['cnn_features'][i].cpu().numpy()
            })
        return results



# Model evaluation

def evaluate_bilstm_cnn(model: BiLSTMCNNClassifier, X_test: torch.Tensor, y_test: torch.Tensor):
    """Comprehensive model evaluation"""
    print(f"\nBiLSTM-CNN Model Performance Evaluation:")
    print("=" * 60)

    model.eval()
    with torch.no_grad():
        # Process test data in batches
        batch_size = cfg.batch_size
        all_probs = []
        all_preds = []

        for i in range(0, len(X_test), batch_size):
            batch_x = X_test[i:i + batch_size]
            output = model(batch_x)
            probs = F.softmax(output['logits'], dim=1)
            preds = torch.argmax(probs, dim=1)

            all_probs.append(probs)
            all_preds.append(preds)

        test_probs = torch.cat(all_probs, dim=0)
        test_pred = torch.cat(all_preds, dim=0)

        # Calculate metrics
        metrics = calculate_metrics(y_test, test_probs, test_pred)
        overall_acc = (test_pred == y_test).float().mean().item()

        print(f"Overall Accuracy: {overall_acc * 100:.2f}%")
        print(f"Mean PRC-AUC: {metrics['mean_prc_auc']:.4f}")
        print(f"Macro Precision: {metrics['precision']:.4f}")
        print(f"Log Loss: {metrics['log_loss']:.4f}")
        print(f"Average Confidence: {metrics['confidence']:.4f}")

        print(f"\nPer-class PRC-AUC:")
        for i, (wear_name, prc_auc) in enumerate(zip(WEAR_TYPES.values(), metrics['prc_auc_per_class'])):
            print(f"  {i:2d}. {wear_name:35s}: {prc_auc:.4f}")

        return metrics



# Production deployment interface

class ProductionBiLSTMCNNClassifier:
    """Production-ready BiLSTM-CNN wear type classifier"""

    def __init__(self, model_path: str = "bilstm_cnn_wear_17types.pth"):
        """Load trained model for production use"""
        try:
            checkpoint = torch.load(model_path, map_location=cfg.device)
            self.model = BiLSTMCNNClassifier(checkpoint['config']).to(cfg.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.wear_types = checkpoint['wear_types']
            self.model.eval()
            print("Production BiLSTM-CNN classifier loaded successfully!")
        except FileNotFoundError:
            print("Model file not found. Training new model...")
            self.model, _, _ = train_bilstm_cnn(cfg)
            self.wear_types = WEAR_TYPES

    def classify_time_series(self, time_series_data: List[List[List[float]]]) -> List[str]:
        """
        Classify wear types from time series data

        Args:
            time_series_data: List of sequences, each sequence is a list of
                            [x, y, t, process_param_1, ..., process_param_20]
        Returns:
            List[str]: Wear type names
        """
        # Convert to tensor
        data_tensor = torch.tensor(time_series_data, device=cfg.device, dtype=torch.float32)

        return predict_wear_type(self.model, data_tensor)

    def classify_single_sequence(self, sequence_data: List[List[float]]) -> str:
        """
        Classify wear type for a single time series sequence

        Args:
            sequence_data: Single sequence [[x,y,t,param1,...,param20], ...]

        Returns:
            str: Wear type name
        """
        data_tensor = torch.tensor([sequence_data], device=cfg.device, dtype=torch.float32)
        wear_types = predict_wear_type(self.model, data_tensor)
        return wear_types[0]

    def classify_with_feature_analysis(self, time_series_data: List[List[List[float]]]):
        """Classify with LSTM and CNN feature analysis for interpretability"""
        data_tensor = torch.tensor(time_series_data, device=cfg.device, dtype=torch.float32)
        return predict_with_features(self.model, data_tensor)



# Usage demonstration

def usage_demonstration():
    """Demonstrate how to use the BiLSTM-CNN classifier"""
    print(f"\nBiLSTM-CNN Time Series Usage Example:")
    print("=" * 60)

    print("Example 1: Single sequence classification")
    print("-" * 40)

    # Generate example sequence (64 timesteps)
    example_sequence = []
    for t in range(64):
        x, y = 0.5, 0.3  # Fixed spatial position
        time_norm = t / 64.0  # Normalized time

        # 20 process parameters with realistic patterns
        process_params = [
                             0.6 + 0.1 * math.sin(t * 0.1),  # Temperature oscillation
                             0.4 + 0.05 * t / 64,  # Current density increasing
                             0.5 + 0.02 * random.random(),  # Voltage variation
                             0.7 - 0.1 * t / 64,  # Electrolyte decreasing
                             0.3 + 0.4 * t / 64,  # Fluoride increasing (corrosion)
                             0.8 - 0.2 * t / 64,  # Carbon density decreasing
                             0.4 + 0.3 * t / 64,  # Steel resistance increasing
                             0.6,  # Cell resistance
                             0.5 + 0.1 * math.cos(t * 0.15),  # Liquid level oscillation
                             0.4 + 0.2 * t / 64,  # Gas pressure increasing
                             0.3 + 0.4 * math.sin(t * 0.2),  # Vibration pattern
                             0.5,  # Magnetic field
                             0.2 + 0.5 * t / 64,  # Impurity content increasing
                             7.0 - 0.5 * t / 64,  # pH decreasing
                             0.8 - 0.3 * t / 64,  # Conductivity decreasing
                         ] + [0.5 + 0.1 * random.random() for _ in range(5)]  # Additional 5 parameters

        timestep_data = [x, y, time_norm] + process_params
        example_sequence.append(timestep_data)

    # Initialize classifier
    classifier = ProductionBiLSTMCNNClassifier()

    # Classify single sequence
    wear_type = classifier.classify_single_sequence(example_sequence)
    print(f"Input: Time series with 64 timesteps, each with 23 features")
    print(f"Output: {wear_type}")

    print("\nExample 2: Batch classification with feature analysis")
    print("-" * 40)

    # Generate multiple sequences with different patterns
    batch_sequences = []
    expected_types = ["Normal", "High Temperature", "High wear"]

    for seq_id in range(3):
        sequence = []
        for t in range(32):  # Shorter sequences for demo
            x = 0.2 + 0.6 * seq_id / 2  # Different spatial positions
            y = 0.3 + 0.4 * seq_id / 2
            time_norm = t / 32.0

            # Different process parameter patterns for each sequence
            if seq_id == 0:  # Normal conditions
                base_params = [0.5, 0.5, 0.5, 0.7, 0.3, 0.8, 0.4, 0.6, 0.5, 0.4,
                               0.3, 0.5, 0.2, 7.0, 0.8, 0.5, 0.5, 0.5, 0.5, 0.5]
            elif seq_id == 1:  # High temperature conditions (surface cracks likely)
                base_params = [0.9, 0.6, 0.5, 0.6, 0.4, 0.7, 0.5, 0.6, 0.5, 0.5,
                               0.5, 0.5, 0.3, 6.8, 0.7, 0.6, 0.6, 0.6, 0.6, 0.6]
            else:  # High corrosion conditions (steel bar corrosion likely)
                base_params = [0.7, 0.5, 0.5, 0.5, 0.8, 0.6, 0.8, 0.7, 0.5, 0.4,
                               0.4, 0.5, 0.7, 6.2, 0.6, 0.7, 0.7, 0.7, 0.7, 0.7]

            # Add temporal evolution
            temporal_factor = 1.0 + 0.3 * time_norm * seq_id / 2
            process_params = [param * temporal_factor for param in base_params]

            timestep_data = [x, y, time_norm] + process_params
            sequence.append(timestep_data)

        batch_sequences.append(sequence)

    # Classify batch with feature analysis
    detailed_results = classifier.classify_with_feature_analysis(batch_sequences)

    print(f"Input: 3 time series sequences with different patterns")
    for i, result in enumerate(detailed_results):
        print(f"  Sequence {i + 1} ({expected_types[i]} pattern):")
        print(f"    Predicted: {result['wear_type']}")
        print(f"    Confidence: {result['confidence']:.4f}")
        print(f"    LSTM feature norm: {np.linalg.norm(result['lstm_features']):.2f}")
        print(f"    CNN feature norm: {np.linalg.norm(result['cnn_features']):.2f}")



# Advanced usage examples

def advanced_usage_examples():
    """Show advanced usage patterns"""
    print(f"\nAdvanced BiLSTM-CNN Usage Examples:")
    print("=" * 60)

    print("Real-time wear pattern analysis:")
    print("-" * 40)

    classifier = ProductionBiLSTMCNNClassifier()

    # Simulate different wear evolution patterns
    wear_patterns = {
        "gradual_corrosion": {
            "description": "Gradual steel bar corrosion over time",
            "temp_trend": lambda t: 0.6 + 0.1 * t / 64,
            "corr_trend": lambda t: 0.3 + 0.5 * t / 64,
            "resist_trend": lambda t: 0.4 + 0.4 * t / 64
        },
        "thermal_shock": {
            "description": "Sudden temperature increase causing surface cracks",
            "temp_trend": lambda t: 0.5 + 0.4 * (1 if t > 32 else 0),
            "corr_trend": lambda t: 0.3 + 0.1 * t / 64,
            "resist_trend": lambda t: 0.4 + 0.1 * t / 64
        },
        "mechanical_damage": {
            "description": "Vibration-induced mechanical damage",
            "temp_trend": lambda t: 0.6 + 0.1 * math.sin(t * 0.3),
            "corr_trend": lambda t: 0.3,
            "resist_trend": lambda t: 0.4 + 0.2 * (t / 64) ** 2
        }
    }

    for pattern_name, pattern_info in wear_patterns.items():
        sequence = []
        for t in range(64):
            x, y = 0.5, 0.5  # Fixed position
            time_norm = t / 64.0

            # Apply pattern-specific trends
            temperature = pattern_info["temp_trend"](t)
            corrosion = pattern_info["corr_trend"](t)
            resistance = pattern_info["resist_trend"](t)

            # Create full parameter set
            process_params = [
                                 temperature,  # Temperature
                                 0.5,  # Current density
                                 0.5,  # Voltage
                                 0.7,  # Electrolyte
                                 corrosion,  # Fluoride (corrosion indicator)
                                 0.8,  # Carbon density
                                 resistance,  # Steel resistance
                                 0.6,  # Cell resistance
                                 0.5,  # Liquid level
                                 0.4,  # Gas pressure
                                 0.3 + 0.2 * (1 if pattern_name == "mechanical_damage" else 0),  # Vibration
                             ] + [0.5 + 0.1 * random.random() for _ in range(9)]  # Other parameters

            timestep_data = [x, y, time_norm] + process_params
            sequence.append(timestep_data)

        # Classify the pattern
        predicted_type = classifier.classify_single_sequence(sequence)
        print(f"{pattern_name:20s}: {predicted_type}")
        print(f"{'':22s} ({pattern_info['description']})")



# Main execution

if __name__ == "__main__":
    print("Device:", cfg.device)

    # Train BiLSTM-CNN model
    model, X_test, y_test = train_bilstm_cnn(cfg)

    # Evaluate model with comprehensive metrics
    print("\n" + "=" * 60)
    metrics = evaluate_bilstm_cnn(model, X_test, y_test)

    # Show usage demonstration
    usage_demonstration()

    # Show advanced examples
    advanced_usage_examples()

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': cfg,
        'wear_types': WEAR_TYPES
    }, 'bilstm_cnn_wear_17types.pth')
    print(f"\nModel saved to: bilstm_cnn_wear_17types.pth")

    print(f"\n" + "=" * 60)
    print("BiLSTM-CNN 17-Type Wear Classifier Summary:")
    print("=" * 60)
    print("BiLSTM-CNN neural network trained successfully")
    print("17 wear types classification capability")
    print("Bidirectional LSTM for temporal pattern learning")
    print("Multi-scale CNN for local feature extraction")
    print("Attention-based feature fusion mechanism")
    print("Comprehensive evaluation metrics implemented")
    print("Ready for production deployment")

    print(f"\nKey Performance Metrics:")
    print(f"  Mean PRC-AUC: {metrics['mean_prc_auc']:.4f}")
    print(f"  Macro Precision: {metrics['precision']:.4f}")
    print(f"  Log Loss: {metrics['log_loss']:.4f}")
    print(f"  Average Confidence: {metrics['confidence']:.4f}")

    print(f"\nModel Architecture:")
    print(f"  Input: Time series sequences [{cfg.seq_length}, {cfg.input_dim}]")
    print(f"  BiLSTM: {cfg.lstm_num_layers} layers, {cfg.lstm_hidden_size} hidden units")
    print(f"  Multi-CNN: {cfg.cnn_channels} channels, kernels {cfg.kernel_sizes}")
    print(f"  Fusion: Attention-based LSTM+CNN feature combination")
    print(f"  Output: Wear type classification (17 classes)")

    print(f"\nDeployment Instructions:")
    print("1. Collect time series data: [seq_length, 23] per sample")
    print("2. Features per timestep: [x, y, t] + 20 process parameters")
    print("3. Load model: ProductionBiLSTMCNNClassifier()")
    print("4. Classify: classifier.classify_time_series(data)")
    print("5. Output: List of wear type names")

    print(f"\nReady for cathode wear monitoring with BiLSTM-CNN!")

    print(f"\n" + "=" * 60)
    print("BILSTM-CNN TIME SERIES CLASSIFIER READY")
    print("=" * 60)
    print("Architecture: Bidirectional LSTM + Multi-scale CNN")
    print("Temporal modeling: BiLSTM captures long-term dependencies")
    print("Local patterns: CNN extracts multi-scale local features")
    print("Feature fusion: Attention mechanism combines LSTM+CNN")
    print("Robustness: Dropout, batch norm, gradient clipping")
    print("Production ready: Complete API interface with feature analysis")
