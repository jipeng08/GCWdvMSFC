import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import numpy as np
import pandas as pd

# Import modules for generating Tc, Td, and Tx features
from layers_BiLSTM_CNN import BiLSTM_CNN
from layers_1DCNN_with_ICBAM import OneDCNN_ICBAM
from layers_CRF_with_TransR import CRF_TransR

# Load labels from CSV file
def load_labels(label_file, wear_mapping, risk_mapping):
    labels = pd.read_csv(label_file)

    # Map wear categories and risk levels
    labels['Wear categories'] = labels['Wear categories'].map(wear_mapping)
    labels['Risk level'] = labels['Risk level'].apply(
        lambda x: max(risk_mapping[level] for level in x.split('/')) if '/' in x else risk_mapping[x]
    )

    return (
        tf.keras.utils.to_categorical(labels['Wear categories'].values, num_classes=len(wear_mapping)),
        tf.keras.utils.to_categorical(labels['Risk level'].values, num_classes=len(risk_mapping))
    )

# Load feature files
def load_features(feature_files):
    return [np.load(file) for file in feature_files]

# Multi-Head Attention Layer
class MultiHeadAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)

    def call(self, query, value):
        return self.mha(query=query, value=value)

# AAW Model Definition
class AAWModel(tf.keras.Model):
    def __init__(self, input_dim, num_wear_classes, num_risk_classes):
        super(AAWModel, self).__init__()

        # Multi-head attention
        self.attention = MultiHeadAttention(embed_dim=input_dim, num_heads=4)

        # 1x1 Convolution for feature compression
        self.conv1x1 = layers.Conv1D(filters=1, kernel_size=1, activation='relu')

        # Dense layers for classification
        self.global_pool = layers.GlobalAveragePooling1D()
        self.fc1 = layers.Dense(128, activation='relu')
        self.batch_norm = layers.BatchNormalization()

        self.fc_wear = layers.Dense(num_wear_classes, activation='softmax')
        self.fc_risk = layers.Dense(num_risk_classes, activation='softmax')

    def call(self, inputs):
        Tc, Td, Tx = inputs

        # Attention mechanism
        attn_output = self.attention(Tc, Td)

        # Feature fusion
        Zj = Tc + Td
        Zk = Tc * Td
        Zr = tf.maximum(Tc, Td)

        # Concatenate features and apply convolution
        Z_concat = tf.stack([Zj, Zk, Zr], axis=1)  # Shape: (batch, 3, seq_len, feature_dim)
        Z_concat = tf.transpose(Z_concat, perm=[0, 2, 1, 3])
        Z_compressed = self.conv1x1(tf.reshape(Z_concat, [-1, Z_concat.shape[2], Z_concat.shape[3]]))

        # Fuse with Tx and apply pooling
        fused_features = Z_compressed + Tx
        pooled_features = self.global_pool(fused_features)

        # Fully connected layers
        x = self.fc1(pooled_features)
        x = self.batch_norm(x)

        # Outputs
        wear_output = self.fc_wear(x)
        risk_output = self.fc_risk(x)

        return wear_output, risk_output

if __name__ == "__main__":
    # Initialize feature extraction models
    long_trend_extractor = BiLSTM_CNN(input_size=128, hidden_size=256)
    short_cycle_extractor = OneDCNN_ICBAM(input_channels=128, output_channels=256)
    knowledge_feature_extractor = CRF_TransR(input_size=128, hidden_size=256)

    # Example input data for feature extraction
    input_data = np.random.rand(32, 100, 64).astype(np.float32)  # Example input

    # Extract features
    Tc = long_trend_extractor(input_data)  # Long-term trend features
    Td = short_cycle_extractor(input_data)  # Short-term cycle features
    Tx = knowledge_feature_extractor(input_data)  # Knowledge features

    # File paths
    feature_files = [
        '/GCWdvMSFC/la_bottom uplift fracture_demo.npy',
        '/GCWdvMSFC/la_surface cracks_demo.npy',
        '/GCWdvMSFC/la_transverse cracks_demo.npy',
        '/GCWdvMSFC/la_longitudinal cracks_demo.npy',
        '/GCWdvMSFC/la_local pitting_demo.npy',
        '/GCWdvMSFC/la_surface corrosion_demo.npy',
        '/GCWdvMSFC/la_damaged shell_demo.npy',
        '/GCWdvMSFC/la_leakage of cell_demo.npy',
        '/GCWdvMSFC/la_steel bar layered denudation_demo.npy'
        '/GCWdvMSFC/la_corner or local erosion_demo.npy',
        '/GCWdvMSFC/la_deep pit abrasion_demo.npy',
        '/GCWdvMSFC/la_erosion pit group_demo.npy',
        '/GCWdvMSFC/la_ion mixture infiltration_demo.npy',
        '/GCWdvMSFC/la_layered erosion_demo.npy',
        '/GCWdvMSFC/la_no wear_initial stability_demo.npy',
        '/GCWdvMSFC/la_surface wear_demo.npy',
        '/GCWdvMSFC/la_steel bar corrosion_demo.npy'
    ]
    label_file = '/GCWdvMSFC/labels_wear_risk.csv'

    # Mappings for wear types and risk levels
    wear_mapping = {
        "Initial stability no wear": 0,
        "Surface wear": 1,
        "Surface cracks": 2,
        "Surface corrosion": 3,
        "Local pitting": 4,
        "Transverse cracks": 5,
        "Longitudinal cracks": 6,
        "Ion mixture infiltration": 7,
        "Corner or local erosion": 8,
        "Bottom uplift fracture": 9,
        "Deep pit abrasion": 10,
        "Layered erosion": 11,
        "Erosion pit group": 12,
        "Steel bar corrosion": 13,
        "Steel bar layered denudation": 14,
        "Damaged shell": 15,
        "Leakage of cell": 16
    }
    risk_mapping = {
        "Non": 0,
        "High": 1,
        "Extreme": 2
    }

    # Load features and labels
    features = load_features(feature_files)
    target_wear, target_risk = load_labels(label_file, wear_mapping, risk_mapping)

    # Convert features to TensorFlow tensors
    Tc, Td, Tx = map(tf.convert_to_tensor, (Tc, Td, Tx))

    # Define and compile the model
    model = AAWModel(input_dim=Tc.shape[-1], num_wear_classes=len(wear_mapping), num_risk_classes=len(risk_mapping))
    model.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                  loss=['categorical_crossentropy', 'categorical_crossentropy'],
                  metrics=['accuracy'])

    # Train the model
    model.fit(x=[Tc, Td, Tx],
              y=[target_wear, target_risk],
              batch_size=32,
              epochs=40,
              validation_split=0.2)

    # Predict outputs
    wear_pred, risk_pred = model.predict([Tc, Td, Tx])
    print("Predicted Wear Types:", tf.argmax(wear_pred, axis=1))
    print("Predicted Risk Levels:", tf.argmax(risk_pred, axis=1))
