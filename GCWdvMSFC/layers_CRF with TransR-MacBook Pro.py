import numpy as np
import pandas as pd
import random

from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

# -----------------------------------
# 1. Simulate real-time industrial data
# -----------------------------------

def generate_real_time_data(num_indicators=16, num_samples=400):
    """
    Generate simulated real-time industrial signals.
    Each indicator produces a time series.
    """
    data = np.array([
        [random.uniform(-3, 3) for _ in range(num_samples)]
        for _ in range(num_indicators)
    ]).T
    return data

real_time_data = generate_real_time_data()

columns = [f"Feature_{i+1}" for i in range(real_time_data.shape[1])]
df = pd.DataFrame(real_time_data, columns=columns)

# -----------------------------------
# 2. Expert-rule based anomaly detection
# -----------------------------------

# Compute mean and standard deviation of each indicator
mean_std = df.agg(['mean', 'std']).T

# Define upper and lower anomaly thresholds
upper = mean_std['mean'] + 2 * mean_std['std']
lower = mean_std['mean'] - 2 * mean_std['std']

# -----------------------------------
# 3. Construct temporal features using a sliding window
# -----------------------------------

window_size = 5
sequence_features = []

for i in range(len(df) - window_size + 1):
    window = df.iloc[i:i+window_size]
    sequence_features.append(window.values)

sequence_features = np.array(sequence_features)

# -----------------------------------
# 4. Construct empirical knowledge triples
# -----------------------------------

"""
These triples represent causal relationships derived from
industrial experience and domain knowledge.
"""

triples = np.array([
    ["Electrolyte_fluctuation", "causes", "Sodium_penetration"],
    ["Sodium_penetration", "leads_to", "Al4C3_formation"],
    ["Al4C3_formation", "accelerates", "Cathode_wear"],
    ["Voltage_instability", "indicates", "Electrolyte_fluctuation"],
    ["Resistance_increase", "indicates", "Cathode_wear"]
])

triples_factory = TriplesFactory.from_labeled_triples(triples)

# -----------------------------------
# 5. Train TransR knowledge embedding model
# -----------------------------------

result = pipeline(
    training=triples_factory,
    model="TransR",
    model_kwargs=dict(embedding_dim=50),
    training_kwargs=dict(num_epochs=50),
)

model = result.model

# Extract entity embeddings
entity_embeddings = model.entity_representations[0](
    indices=None
).detach().cpu().numpy()

# Extract relation embeddings
relation_embeddings = model.relation_representations[0](
    indices=None
).detach().cpu().numpy()

# -----------------------------------
# 6. Generate risk labels using expert rules
# -----------------------------------

labels = []

for seq in sequence_features:

    # If any indicator exceeds anomaly thresholds
    if np.any(seq > upper.mean()) or np.any(seq < lower.mean()):
        labels.append("high_risk")
    else:
        labels.append("normal")

# -----------------------------------
# 7. Construct knowledge-guided features Tx
# Tx = [St, Ek]
# -----------------------------------

# Simulated CRF state probability vector St
St = np.random.dirichlet([1,1,1,1], size=len(labels))

# Knowledge embedding vector Ek (average entity embedding)
Ek = entity_embeddings.mean(axis=0)

# Fuse CRF state vector and knowledge embedding
Tx = np.array([np.concatenate([st, Ek]) for st in St])

# -----------------------------------
# 8. Build the final dataset
# -----------------------------------

dataset = pd.DataFrame({
    "knowledge_feature_Tx": [list(v) for v in Tx],
    "label": labels
})

print(dataset.head())
