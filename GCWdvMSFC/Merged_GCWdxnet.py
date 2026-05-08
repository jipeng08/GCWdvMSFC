import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Conv1D, Attention, Dense, GlobalAveragePooling1D
from tensorflow.keras.layers import MultiHeadAttention, Add, Flatten, LayerNormalization
from tensorflow.keras.layers import Input, Conv1D, Multiply, Add, GlobalAveragePooling1D, Dense, Reshape, Activation
from tensorflow.keras.layers import GlobalMaxPooling1D, Concatenate, LayerNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Input, MultiHeadAttention, Dense, Multiply, Concatenate, GlobalAveragePooling1D
from pykeen.triples import TriplesFactory
from pykeen.models import TransR
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Conv1D, MultiHeadAttention, Add, Multiply, Concatenate, GlobalAveragePooling1D, Dense, LayerNormalization, Flatten, TimeDistributed
from tensorflow.keras.layers import Embedding
import tensorflow_addons as tfa
import os
import sys
from setuptools import find_packages, setup
from setuptools.command.install import install
from subprocess import call, check_output
from sys import platform
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import LearningRateScheduler
import os


# BiLSTM-CNN Long-trem Trend Feature Tc Extraction Model
# 1. Build the model
def build_model(input_shape):
    # Input layer
    input_layer = Input(shape=input_shape)

    # 2. BiLSTM layer to extract long-term trend features (Tc)
    # Use Bidirectional LSTM to extract long-term features from time series data
    lstm_out = Bidirectional(LSTM(128, return_sequences=True))(input_layer)  

    # Reshape BiLSTM output to match CNN input shape
    reshaped_lstm_out = Reshape(input_shape)(lstm_out)  # Adjust to match CNN input: (None, timesteps, features)

    # Example usage
    input_shape = (100, 32)  # Example: 100 timesteps, 32 features
    model = build_model(input_shape)
    model.summary()

    # 3. CNN layer to extract local features (Ts)
    # Use two 1D convolutional layers to extract local patterns with ReLU activation function
    cnn_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(
        input_layer)  # Output shape: (None, timesteps, 64)
    cnn_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(
        cnn_out)  # Output shape: (None, timesteps, 64)

    # 4. Add 1x1 convolution (SCconv) module
    # SCconv module for feature compression to enhance model representation and reduce computational cost
    scconv_out = Conv1D(128, kernel_size=1, activation='relu', padding='same')(cnn_out)

    # 5. Merge LSTM and CNN features
    # Use Add layer to merge lstm_out and scconv_out features
    merged = Add()([lstm_out, scconv_out])

    # 6. Multi-head attention module to fuse features
    # Use multi-head attention to process the merged features and capture important relationships between time steps
    attention_output = MultiHeadAttention(num_heads=4, key_dim=128)(merged, merged)
    attention_output = LayerNormalization()(attention_output)  # Layer normalization for stability

    # 7. Output the fused features (Tc)
    # Use global average pooling to extract the final fused features
    global_avg_pooling = GlobalAveragePooling1D()(attention_output)

    # Build the model
    model = Model(inputs=input_layer, outputs=global_avg_pooling)

    return model

# 8. Build the model

input_shape = (data.shape[1], data.shape[2])
model = build_model(input_shape)

# 9. Model summary
# Print model structure information
model.summary()

# 10. Extract fused features (Tc)
# Assume the input data is ready
fused_features = model.predict(data)
print(f'Fused Features (Tc):\n{fused_features}')

# 1D CNN with ResBlock-CBAM Model for Short-Term Period Feature Extraction

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, Multiply, Add, GlobalAveragePooling1D, Dense, Reshape, Activation
from tensorflow.keras.layers import GlobalMaxPooling1D, Concatenate, LayerNormalization
from tensorflow.keras.optimizers import Adam

# 1. CBAM module
# Convolutional Block Attention Module (CBAM) including both channel and spatial attention
def cbam_block(input_feature, ratio=8):
    # Channel Attention Module
    channel = input_feature.shape[-1]
    avg_pool = GlobalAveragePooling1D()(input_feature)
    max_pool = GlobalMaxPooling1D()(input_feature)
    shared_dense = Dense(channel // ratio, activation='relu')
    avg_out = shared_dense(avg_pool)
    max_out = shared_dense(max_pool)
    channel_out = Dense(channel, activation='sigmoid')(avg_out + max_out)
    channel_out = Reshape((1, channel))(channel_out)
    channel_refined = Multiply()([input_feature, channel_out])

    # Spatial Attention Module
    avg_pool_spatial = tf.reduce_mean(channel_refined, axis=-1, keepdims=True)
    max_pool_spatial = tf.reduce_max(channel_refined, axis=-1, keepdims=True)
    spatial_out = Concatenate(axis=-1)([avg_pool_spatial, max_pool_spatial])
    spatial_out = Conv1D(1, kernel_size=7, activation='sigmoid', padding='same')(spatial_out)
    spatial_refined = Multiply()([channel_refined, spatial_out])

    return spatial_refined


# 2. Residual Block with CBAM
def resblock_cbam(input_feature, filters, kernel_size=3):
    conv_out = Conv1D(filters, kernel_size=kernel_size, padding='same', activation='relu')(input_feature)
    conv_out = Conv1D(filters, kernel_size=kernel_size, padding='same', activation='relu')(conv_out)
    cbam_out = cbam_block(conv_out)
    res_out = Add()([input_feature, cbam_out])  # Residual connection
    return res_out


# 3. Build the model
def build_model(input_shape):
    # Input layer
    input_layer = Input(shape=input_shape)

    # 4. Initial convolution block
    conv_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(input_layer)

    # 5. Residual Block with CBAM
    res_cbam_out = resblock_cbam(conv_out, filters=64)

    # 6. Next convolution block
    next_conv_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(res_cbam_out)

    # 7. Global pooling to extract fused features
    global_avg_pooling = GlobalAveragePooling1D()(next_conv_out)

    # 8. Output layer (for final fused features)
    output_layer = Dense(1, activation='linear')(global_avg_pooling)  # Example of regression output

    # Build the model
    model = Model(inputs=input_layer, outputs=output_layer)

    return model


# 9. Example Data
# Assuming `data` is a NumPy array with shape (num_samples, num_data_points, num_features)
# Example: Let's assume you have data with shape (100, 400, 4) for 100 samples, each having 400 data points and 4 features
num_samples = 100
num_data_points = 400
num_features = 4

# Generating random data for testing
data = np.random.randn(num_samples, num_data_points, num_features)

# 10. Build the model
input_shape = (data.shape[1], data.shape[2])  # (num_data_points, num_features)
model = build_model(input_shape)

# 11. Model summary
model.summary()

# 12. Extract fused features
# Assume input data `data` is ready (e.g., the loaded data)
fused_features = model.predict(data)
print("Fused Features (Td):")
print(fused_features)


# CRF with TransR layer knowledgement Extraction Model

import numpy as np
import pandas as pd
from pykeen.triples import TriplesFactory
from pykeen.models import TransR

# Simulate real-time data input
# 16 indicators with 400 values each, generated in real-time
import random

def generate_real_time_data(num_indicators=16, num_samples=400):
    data = np.array([
        [random.uniform(-3, 3) for _ in range(num_samples)] for _ in range(num_indicators)
    ]).T
    return data

# Generate real-time data
real_time_data = generate_real_time_data()

# Convert real-time data to a DataFrame
columns = [f"Feature_{i+1}" for i in range(real_time_data.shape[1])]
df = pd.DataFrame(real_time_data, columns=columns)

# Compute mean and standard deviation for each feature
mean_std = df.agg(['mean', 'std']).T

# Define thresholds for anomaly detection
thresholds = {
    "upper": mean_std['mean'] + 2 * mean_std['std'],
    "lower": mean_std['mean'] - 2 * mean_std['std']
}

# Define sliding window size
window_size = 5  # For example, a window of 5 time steps

# Create a dataset with sliding window
sequence_features = []
for i in range(len(df) - window_size + 1):
    window = df.iloc[i:i+window_size, :]
    sequence_features.append(window.values)

# Convert to NumPy array for further processing
sequence_features = np.array(sequence_features)

# Function to prepare triples for knowledge graph embedding
def prepare_triples(features):
    """
    Create triples (subject, predicate, object) for knowledge graph embedding.
    For simplicity, use timestep indices as subjects and features as objects.
    """
    triples = []
    for i, sequence in enumerate(features):
        for j, feature in enumerate(sequence):
            triples.append((f"time_{i}", f"feature_{j}", f"value_{np.round(np.mean(feature), 2)}"))
    return triples

# Prepare triples for the knowledge graph
triples = prepare_triples(sequence_features)
triples_factory = TriplesFactory.from_labeled_triples(
    triples=[(str(s), str(p), str(o)) for s, p, o in triples]
)

# Train TransR model
model = TransR(
    triples_factory=triples_factory,
    embedding_dim=50  # Set embedding dimensions
)

model.train(triples_factory, num_epochs=10, batch_size=128)

# Extract embeddings for analysis
entity_embeddings = model.entity_representations[0](indices=None).detach().numpy()
relation_embeddings = model.relation_representations[0](indices=None).detach().numpy()

# Combine entity embeddings with labels
labels = []
for seq in sequence_features:
    if any(value > thresholds['upper'].mean() or value < thresholds['lower'].mean() for value in seq):
        labels.append("high risk")
    else:
        labels.append("no high risk")

embedded_data = pd.DataFrame({
    "entity_embedding": [list(embedding) for embedding in entity_embeddings],
    "relation_embedding": [list(embedding) for embedding in relation_embeddings[:len(entity_embeddings)]],
    "label": labels
})

# Display the resulting DataFrame
def display_dataframe_to_user(name, dataframe):
    import ace_tools as tools
    tools.display_dataframe_to_user(name=name, dataframe=dataframe)

display_dataframe_to_user(name="Knowledge Graph Embeddings with Labels", dataframe=embedded_data)


#AAW features coupling and wear diagnosis
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Conv1D, MultiHeadAttention, Add, Multiply, Concatenate, \
    GlobalMaxPooling1D, Dense, LayerNormalization, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical


def bilstm_cnn_module(input_shape):
    input_layer = Input(shape=input_shape)
    # BiLSTM for long-term trend extraction
    lstm_out = Bidirectional(LSTM(64, return_sequences=True))(input_layer)
    # CNN for local feature extraction
    cnn_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(input_layer)
    cnn_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(cnn_out)
    # Feature compression
    scconv_out = Conv1D(128, kernel_size=1, activation='relu', padding='same')(cnn_out)
    # Merge LSTM and CNN features
    merged = Add()([lstm_out, scconv_out])
    # Multi-Head Attention for feature refinement
    attention_out = MultiHeadAttention(num_heads=4, key_dim=128)(merged, merged)
    attention_out = LayerNormalization()(attention_out)
    return Model(inputs=input_layer, outputs=attention_out, name='BiLSTM_CNN_Module')


def resblock_cbam_module(input_shape):
    input_layer = Input(shape=input_shape)
    # Initial convolution block
    conv_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(input_layer)
    # Residual Block with CBAM
    res_out = Conv1D(128, kernel_size=3, padding='same', activation='relu')(conv_out)
    res_out = Conv1D(128, kernel_size=3, padding='same', activation='relu')(res_out)
    # Channel Attention
    channel = res_out.shape[-1]
    avg_pool = GlobalMaxPooling1D()(res_out)
    shared_dense = Dense(channel // 8, activation='relu')
    channel_out = Dense(channel, activation='sigmoid')(shared_dense(avg_pool))
    channel_out = tf.reshape(channel_out, (-1, 1, channel))
    channel_refined = Multiply()([res_out, channel_out])
    # Spatial Attention
    avg_pool_spatial = tf.reduce_mean(channel_refined, axis=-1, keepdims=True)
    max_pool_spatial = tf.reduce_max(channel_refined, axis=-1, keepdims=True)
    spatial_out = Concatenate(axis=-1)([avg_pool_spatial, max_pool_spatial])
    spatial_out = Conv1D(1, kernel_size=7, activation='sigmoid', padding='same')(spatial_out)
    spatial_refined = Multiply()([channel_refined, spatial_out])
    # Residual connection
    res_cbam_out = Add()([input_layer, spatial_refined])
    return Model(inputs=input_layer, outputs=res_cbam_out, name='ResBlock_CBAM_Module')


def aaw_module(tc, td):
    # Attention for Tc and Td
    attention_tc = MultiHeadAttention(num_heads=4, key_dim=64)(tc, tc)
    attention_td = MultiHeadAttention(num_heads=4, key_dim=64)(td, td)
    # Weights for Tc and Td
    tc_weight = Dense(1, activation='sigmoid')(attention_tc)
    td_weight = Dense(1, activation='sigmoid')(attention_td)
    # Apply weights
    weighted_tc = Multiply()([tc, tc_weight])
    weighted_td = Multiply()([td, td_weight])
    # Fused features
    fused_feature = Concatenate(axis=-1)([weighted_tc, weighted_td])
    return fused_feature


def gcwdvmsfc_model(input_tc_shape, input_td_shape):
    # Inputs
    input_tc = Input(shape=input_tc_shape, name="Input_Tc")
    input_td = Input(shape=input_td_shape, name="Input_Td")

    # Feature extraction modules
    bilstm_cnn = bilstm_cnn_module(input_tc_shape)
    resblock_cbam = resblock_cbam_module(input_td_shape)

    tc_features = bilstm_cnn(input_tc)
    td_features = resblock_cbam(input_td)

    # Adaptive Attention Weighting
    fused_features = aaw_module(tc_features, td_features)

    # Global Max Pooling and Fully Connected Layers
    gmp_out = GlobalMaxPooling1D()(fused_features)
    dense_out = Dense(128, activation='relu')(gmp_out)
    dense_out = BatchNormalization()(dense_out)
    dense_out = Dropout(0.5)(dense_out)
    final_output = Dense(1, activation='sigmoid', name='Output')(dense_out)

    # Model
    model = Model(inputs=[input_tc, input_td], outputs=final_output, name="GCWdvMSFC_Model")
    model.compile(optimizer=Adam(learning_rate=1e-2), loss='binary_crossentropy', metrics=['accuracy'])
    return model


# Example shapes based on the provided description
input_tc_shape = (100, 128)  # Long-term trend features
input_td_shape = (100, 128)  # Short-term period features

# Create the model
gcwdvmsfc = gcwdvmsfc_model(input_tc_shape, input_td_shape)

# Model summary
gcwdvmsfc.summary()

# Example input data
x_tc = np.random.rand(128, 100, 256)  # Simulated Tc data
x_td = np.random.rand(128, 100, 128)  # Simulated Td data
y_labels = np.random.randint(0, 2, size=(128,))  # Binary labels

# Train the model
gcwdvmsfc.fit([x_tc, x_td], y_labels, batch_size=128, epochs=10)

#GCWdvMSFC
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Conv1D, MultiHeadAttention, Add, Multiply, Concatenate, GlobalAveragePooling1D, Dense, LayerNormalization, Flatten, TimeDistributed
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Embedding
import tensorflow_addons as tfa

# 1. Define BiLSTM-CNN module for long-term trend features (Tc)
def bilstm_cnn_module(input_shape):
    input_layer = Input(shape=input_shape)
    # BiLSTM for long-term trend extraction
    lstm_out = Bidirectional(LSTM(64, return_sequences=True))(input_layer)
    # CNN for local feature extraction
    cnn_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(input_layer)
    cnn_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(cnn_out)
    # 1x1 convolution (SCconv) for feature compression
    scconv_out = Conv1D(128, kernel_size=1, activation='relu', padding='same')(cnn_out)
    # Merge LSTM and CNN features
    merged = Add()([lstm_out, scconv_out])
    # Multi-Head Attention for feature refinement
    attention_out = MultiHeadAttention(num_heads=4, key_dim=64)(merged, merged)
    attention_out = LayerNormalization()(attention_out)
    return Model(inputs=input_layer, outputs=attention_out, name='BiLSTM_CNN_Module')

# 2. Define ResBlock-CBAM module for short-term period features (Td)
def resblock_cbam_module(input_shape):
    input_layer = Input(shape=input_shape)
    # Initial convolution block
    conv_out = Conv1D(128, kernel_size=3, activation='relu', padding='same')(input_layer)
    # Residual Block with CBAM
    res_out = Conv1D(128, kernel_size=3, padding='same', activation='relu')(conv_out)
    res_out = Conv1D(128, kernel_size=3, padding='same', activation='relu')(res_out)
    # Channel Attention Module
    channel = res_out.shape[-1]
    avg_pool = GlobalAveragePooling1D()(res_out)
    max_pool = GlobalAveragePooling1D()(res_out)
    shared_dense = Dense(channel // 8, activation='relu')
    avg_out = shared_dense(avg_pool)
    max_out = shared_dense(max_pool)
    channel_out = Dense(channel, activation='sigmoid')(avg_out + max_out)
    channel_out = tf.reshape(channel_out, (-1, 1, channel))
    channel_refined = Multiply()([res_out, channel_out])
    # Spatial Attention Module
    avg_pool_spatial = tf.reduce_mean(channel_refined, axis=-1, keepdims=True)
    max_pool_spatial = tf.reduce_max(channel_refined, axis=-1, keepdims=True)
    spatial_out = Concatenate(axis=-1)([avg_pool_spatial, max_pool_spatial])
    spatial_out = Conv1D(1, kernel_size=7, activation='sigmoid', padding='same')(spatial_out)
    spatial_refined = Multiply()([channel_refined, spatial_out])
    # Residual connection
    res_cbam_out = Add()([input_layer, spatial_refined])
    return Model(inputs=input_layer, outputs=res_cbam_out, name='ResBlock_CBAM_Module')

# 3. Define AAW module (Adaptive Attention Weighting)
def aaw_module(tc, td):
    # Multi-Head Attention to calculate feature importance
    attention_tc = MultiHeadAttention(num_heads=4, key_dim=64)(tc, tc)
    attention_td = MultiHeadAttention(num_heads=4, key_dim=64)(td, td)
    # Adaptive Attention Weighting (AAW) to fuse features
    tc_weight = Dense(1, activation='sigmoid')(attention_tc)
    td_weight = Dense(1, activation='sigmoid')(attention_td)
    # Apply weights to respective features
    weighted_tc = Multiply()([tc, tc_weight])
    weighted_td = Multiply()([td, td_weight])
    # Concatenate weighted features to produce final fused feature
    fused_feature = Concatenate(axis=-1)([weighted_tc, weighted_td])
    return fused_feature

# 4. Define CRF and TransR module for knowledge-based feature extraction
def crf_transr_module(input_shape):
    input_layer = Input(shape=input_shape)
    # Embedding layer for knowledge representation
    embedding_out = Embedding(input_dim=1000, output_dim=64)(input_layer)
    # CRF Layer
    crf_out = tfa.layers.CRF(128)(embedding_out)
    # TransR component (assuming it's a dense layer for relational learning)
    transr_out = Dense(128, activation='relu')(crf_out)
    return Model(inputs=input_layer, outputs=transr_out, name='CRF_TransR_Module')

# 5. Define GCWdxNet module (combining BiLSTM-CNN, ResBlock-CBAM, AAW, and CRF-TransR)
def gcwdxnet_module(input_tc_shape, input_td_shape, input_knowledge_shape):
    # Tc (long-term features) from BiLSTM-CNN module
    bilstm_cnn_model = bilstm_cnn_module(input_tc_shape)
    input_tc = Input(shape=input_tc_shape)
    tc_output = bilstm_cnn_model(input_tc)

    # Td (short-term features) from ResBlock-CBAM module
    resblock_cbam_model = resblock_cbam_module(input_td_shape)
    input_td = Input(shape=input_td_shape)
    td_output = resblock_cbam_model(input_td)

    # Knowledge-based features from CRF-TransR module
    crf_transr_model = crf_transr_module(input_knowledge_shape)
    input_knowledge = Input(shape=input_knowledge_shape)
    knowledge_output = crf_transr_model(input_knowledge)

    # Fuse Tc and Td using AAW
    fused_feature = aaw_module(tc_output, td_output)

    # Calculate difference between AAW fused features and knowledge-based features
    knowledge_difference = tf.reduce_mean(tf.abs(fused_feature - knowledge_output), axis=-1)
    knowledge_mask = tf.where(knowledge_difference > 0.3, 1.0, 0.0)  # Mask where difference exceeds 30%

    # Apply knowledge-based features to assist AAW decision if difference is high
    adjusted_feature = Multiply()([knowledge_output, knowledge_mask])
    final_fused_feature = Add()([fused_feature, adjusted_feature])

    # Global pooling and final output
    pooled_feature = GlobalAveragePooling1D()(final_fused_feature)
    final_output = Dense(18, activation='softmax')(pooled_feature)  # Output for 18 classes

    # Build and compile the model
    model = Model(inputs=[input_tc, input_td, input_knowledge], outputs=final_output, name='GCWdxNet_Module')
    model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# 6. Data Input for Real-Time Signal
# Assuming real-time signal input with shape (timesteps, features)
# For demonstration purposes, use None for batch size to allow dynamic input
input_tc_shape = (None, 128)  # Placeholder for Tc module input
input_td_shape = (None, 128)   # Placeholder for Td module input
input_knowledge_shape = (None,)  # Placeholder for knowledge input

# Create GCWdxNet model
gcwdxnet_model = gcwdxnet_module(input_tc_shape, input_td_shape, input_knowledge_shape)

# Model summary
gcwdxnet_model.summary()

# Example real-time data input (dummy data for demonstration)
x_real_time_tc = np.random.rand(1, 100, 128)  # Example input for Tc
x_real_time_td = np.random.rand(1, 100, 128)   # Example input for Td
x_real_time_knowledge = np.random.randint(0, 1000, (1, 100))  # Example input for knowledge features

# Predict using real-time signal input
predictions = gcwdxnet_model.predict([x_real_time_tc, x_real_time_td, x_real_time_knowledge])
print(f'Predicted Labels:\n{np.argmax(predictions, axis=1)}')

#train/test

import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import LearningRateScheduler
import math

# Load data for training and validation
train_input_tc = np.load('/GCWdvMSFC/tr_long-term trend_demo.npy')  # Long-term input data for training
train_input_td = np.load('/GCWdvMSFC/tr_short-term period_demo.npy')  # Short-term input data for training
train_y = np.load('/GCWdvMSFC/tr_label_demo.npy')  # Training labels

val_input_tc = np.load('/GCWdvMSFC/val_longterm_demo.npy')  # Long-term input data for validation
val_input_td = np.load('/GCWdvMSFC/val_shortterm_demo.npy')  # Short-term input data for validation
val_y = np.load('/GCWdvMSFC/val_label_demo.npy')  # Validation labels

# Convert labels to categorical
train_y = tf.keras.utils.to_categorical(train_y, num_classes=18)
val_y = tf.keras.utils.to_categorical(val_y, num_classes=18)

# Hyperparameters
label_smoothing = 0.3
initial_learning_rate = 0.01
batch_size = 128
epochs = 10

# Define Learning Rate Scheduler
def step_decay(epoch):
    initial_lrate = 0.01
    drop = 0.1
    epochs_drop = 8
    lrate = initial_lrate * math.pow(drop, math.floor((1 + epoch) / epochs_drop))
    return lrate

# Create GCWdxNet model (Assume the function `gcwdxnet_module` is already defined)
input_tc_shape = (train_input_tc.shape[1], train_input_tc.shape[2])
input_td_shape = (train_input_td.shape[1], train_input_td.shape[2])
model = gcwdxnet_module(input_tc_shape, input_td_shape)  # You need to define gcwdxnet_module in the same script or import it
model.summary()

# Compile the model
loss1 = tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=label_smoothing, reduction=tf.keras.losses.Reduction.AUTO)
adam = Adam(learning_rate=0.0)
model.compile(optimizer=adam, loss=loss1, metrics=['precision', tf.keras.metrics.AUC(name='AUC', multi_label=True)])

# Set up learning rate scheduler
lrate = LearningRateScheduler(step_decay)
callbacks_list = [lrate]

# Train the model
# Custom log loss calculation and confidence score function
def log_loss(y_true, y_pred):
    return tf.reduce_mean(tf.keras.losses.categorical_crossentropy(y_true, y_pred))

def confidence_score(y_pred):
    return tf.reduce_mean(tf.reduce_max(y_pred, axis=-1))
history = model.fit([train_input_tc, train_input_td], train_y, batch_size=batch_size, epochs=epochs, callbacks=callbacks_list,
                    validation_data=([val_input_tc, val_input_td], val_y), verbose=1, shuffle=True, class_weight={0: 0.20, 1: 1.})

# Evaluate model performance on validation set
val_predictions = model.predict([val_input_tc, val_input_td])
log_loss_value = log_loss(val_y, val_predictions).numpy()
confidence = confidence_score(val_predictions).numpy()

print(f'Log Loss: {log_loss_value}')
print(f'Confidence Score: {confidence}')

# Plot training history
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()




