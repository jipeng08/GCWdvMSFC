import numpy as np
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
        x = self.lstm(x)  # Apply LSTM to the convolved output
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
        x = self.lstm(x)  # Apply LSTM to the convolved output
        return x


# SCConv with CRU and SRU
def SCconv_with_CRU(input_layer):
    # First step: SRU for spatial refinement
    sru_out = SRU(128)(input_layer)

    # Second step: CRU for channel refinement
    cru_out = CRU(128)(sru_out)

    return cru_out


# Real-time data generation with three indicators, each having 32 features per timestep
def get_real_time_data(batch_size=1, time_steps=400, num_indicators=3, features_per_indicator=32):
    # Generate random data with 3 indicators, each with 32 features per timestep
    return np.random.random((batch_size, time_steps, num_indicators * features_per_indicator))


# Define the model
def build_model(input_shape, num_classes=None):
    input_layer = Input(shape=input_shape)

    # Feature extraction with SCConv (SRU and CRU)
    scconv_cru_out = SCconv_with_CRU(input_layer)

    # BiLSTM for extracting long-term trend features
    lstm_out = Bidirectional(LSTM(128, return_sequences=True))(scconv_cru_out)
    lstm_out = Dropout(0.5)(lstm_out)

    # Multi-Head Attention layer for feature fusion
    attention_output = MultiHeadAttention(num_heads=4, key_dim=128)(lstm_out, lstm_out)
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


# Define the input shape: 400 time steps, 3 indicators * 32 features per indicator
input_shape = (400, 3 * 32)  # 3 indicators, each with 32 features, for 400 time steps
num_classes = 2  # Example for binary classification

model = build_model(input_shape, num_classes=num_classes)

# Simulating the real-time prediction process
while True:
    # Get real-time data (400 data points with 3 indicators, each with 32 features)
    real_time_data = get_real_time_data(batch_size=1, time_steps=400, num_indicators=3, features_per_indicator=32)

    # Predict with the model
    prediction = model.predict(real_time_data)

    # Print the prediction result
    print(f'Prediction for the current batch of 400 data points: {prediction}')

    # Pause or other mechanism to control the frequency of data fetching
    import time

    time.sleep(1)  # Fetch new data every 1 second
