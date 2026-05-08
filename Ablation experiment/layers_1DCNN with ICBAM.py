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
    avg_out = shared_dense(avg_pool)import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Conv1D, Dense, GlobalAveragePooling1D
from tensorflow.keras.layers import MultiHeadAttention, Add, Dropout, LayerNormalization
from tensorflow.keras.layers import Layer

# SRU Layer: A custom layer for spatial and recurrent processing
class SRU(Layer):
    def __init__(self, filters, **kwargs):
        super(SRU, self).__init__(**kwargs)
        self.filters = filters
        self.conv = Conv1D(filters, kernel_size=1, activation='relu', padding='same')
        self.lstm = LSTM(filters, return_sequences=True)

    def call(self, inputs):
        x = self.conv(inputs)  # Apply 1x1 convolution
        x = self.lstm(x)       # Apply LSTM to the convolved output
        return x

# CRU Layer: A custom layer for combining convolution and recurrent layers
class CRU(Layer):
    def __init__(self, filters, **kwargs):
        super(CRU, self).__init__(**kwargs)
        self.filters = filters
        self.conv = Conv1D(filters, kernel_size=1, activation='relu', padding='same')
        self.lstm = LSTM(filters, return_sequences=True)

    def call(self, inputs):
        x = self.conv(inputs)  # Apply 1x1 convolution
        x = self.lstm(x)       # Apply LSTM to the convolved output
        return x

# SCConv with CRU and SRU
def SCconv_with_CRU(input_layer):
    # First step: SRU for spatial refinement
    sru_out = SRU(128)(input_layer)

    # Second step: CRU for channel refinement
    cru_out = CRU(128)(sru_out)

    return cru_out

# Real-time data generation with 4 indicators, each having features over 400 timesteps
def get_real_time_data(batch_size=1, time_steps=400, num_indicators=4):
    # Generate random data with 4 indicators, each with 400 timesteps
    return np.random.random((batch_size, time_steps, num_indicators))

# Define the model
def build_model(input_shape, num_classes=None):
    input_layer = Input(shape=input_shape)

    # Feature extraction with SCConv (SRU and CRU)
    scconv_cru_out = SCconv_with_CRU(input_layer)

    # BiLSTM for extracting long-term trend features
    lstm_out = Bidirectional(LSTM(128, return_sequences=True))(scconv_cru_out)
    lstm_out = Dropout(0.5)(lstm_out)

    # Multi-Head Attention layer for feature fusion
    attention_output = MultiHeadAttention(num_heads=4, key_dim=64)(lstm_out, lstm_out)
    attention_output = LayerNormalization()(attention_output)

    # Global Average Pooling layer to extract the final feature representation
    global_avg_pooling = GlobalAveragePooling1D()(attention_output)

    # Final Dense layer and Dropout for regularization
    dense_out = Dense(128, activation='relu')(global_avg_pooling)
    dense_out = Dropout(0.5)(dense_out)

    # Output layer (classification or regression)
    if num_classes == 1:  # Binary classification
        output_layer = Dense(1, activation='sigmoid')(dense_out)
    elif num_classes > 1:  # Multi-class classification
        output_layer = Dense(num_classes, activation='softmax')(dense_out)
    else:  # Regression
        output_layer = Dense(1)(dense_out)  # Linear output for regression

    # Build and return the model
    model = Model(inputs=input_layer, outputs=output_layer)
    return model

# Define the input shape: 400 time steps, 4 indicators
input_shape = (400, 4)  # 4 indicators, each with 400 time steps
num_classes = 2  # Example for binary classification

model = build_model(input_shape, num_classes=num_classes)

# Simulating the real-time prediction process
while True:
    # Get real-time data (400 data points with 4 indicators)
    real_time_data = get_real_time_data(batch_size=1, time_steps=400, num_indicators=4)

    # Predict with the model
    prediction = model.predict(real_time_data)

    # Print the prediction result
    print(f'Prediction for the current batch of 400 data points: {prediction}')

    # Pause or other mechanism to control the frequency of data fetching
    import time
    time.sleep(1)  # Fetch new data every 1 second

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
    res_cbam_out = resblock_cbam(conv_out, filters=128)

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




