import numpy as np
import pandas as pd
import os
import torch

from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory


# 1. Load Existing Multi-source Datasets

def load_project_datasets():
    """Load the provided .npy datasets instead of generating dummy data."""
    files = {
        'long_term': 'long-term trend demo.npy',
        'short_term': 'short-term period demo.npy',
        'empirical': 'empirical knowledge demo.npy'
    }
    
    data = {}
    for key, filename in files.items():
        if os.path.exists(filename):
            data[key] = np.load(filename).flatten() # Ensure 1D sequence for time steps
            print(f"[SUCCESS] Loaded {filename}, Shape: {data[key].shape}")
        else:
            print(f"[ERROR] Missing file: {filename}. Please ensure it is in the directory.")
            return None
            
    # Truncate to the minimum length to ensure temporal alignment
    min_len = min([len(v) for v in data.values()])
    for key in data.keys():
        data[key] = data[key][:min_len]
        
    return data

datasets = load_project_datasets()

if datasets is not None:
    Tc_features = datasets['long_term']  
    Td_features = datasets['short_term']  
    empirical_rules = datasets['empirical'] 
    
    time_steps = len(Tc_features)

    
    # 2. Knowledge Graph Embedding via TransR 
   
    # Define empirical knowledge entities and relations as triplets 
    triples = np.array([
        ["Electrolyte_fluctuation", "causes", "Sodium_penetration"],
        ["Sodium_penetration", "leads_to", "Al4C3_formation"],
        ["Al4C3_formation", "accelerates", "Cathode_wear"]
    ])

    triples_factory = TriplesFactory.from_labeled_triples(triples)

    print("\n[INFO] Training TransR model to generate knowledge embeddings...")
    result = pipeline(
        training=triples_factory,
        testing=triples_factory,
        model="TransR",
        model_kwargs=dict(embedding_dim=16), # Small dim for demonstration
        training_kwargs=dict(num_epochs=30, use_tqdm_batching=False),
        device="cpu"
    )

    model = result.model
    entity_mapping = triples_factory.entity_to_id

    # Extract specific Ek components: Ek(E_electrolyte, E_sodium, E_cathode_wear)
    with torch.no_grad():
        all_embeddings = model.entity_representations[0](indices=None).cpu().numpy()

    E_electrolyte = all_embeddings[entity_mapping["Electrolyte_fluctuation"]]
    E_sodium = all_embeddings[entity_mapping["Sodium_penetration"]]
    E_cathode_wear = all_embeddings[entity_mapping["Cathode_wear"]]

    # Concatenate specific target embeddings to form unified Ek
    Ek = np.concatenate([E_electrolyte, E_sodium, E_cathode_wear])
    print(f"[INFO] TransR Knowledge Embedding Ek generated, Shape: {Ek.shape}")

    
    # 3. CRF State Transition Process 
    
    # We use the 'empirical knowledge demo.npy' to act as the evaluation 
    # of the expert rule function f_k .
    
    rule_threshold = np.mean(empirical_rules)
    St_vectors = []

    for t in range(time_steps):
        # f_k evaluation: 1 if abnormal fluctuation detected via empirical data
        f_k_active = 1 if empirical_rules[t] > rule_threshold else 0
        
        # Determine Conditional Probability Vector St 
        # St = [P_normal, P_early, P_Na, P_wear]
        if f_k_active == 1:
            # Rule activated: Probabilities shift towards wear states
            base_probs = np.array([0.15, 0.25, 0.40, 0.20]) 
        else:
            # Normal operation
            base_probs = np.array([0.85, 0.05, 0.05, 0.05])
            
        # Add slight stochastic noise for state transition distribution 
        noise = np.random.uniform(0, 0.02, 4)
        st = base_probs + noise
        st_normalized = st / np.sum(st)
        
        St_vectors.append(st_normalized)

    St_vectors = np.array(St_vectors)
    print(f"[INFO] CRF State Probability Matrix St generated, Shape: {St_vectors.shape}")

    
    # 4. Feature Fusion and Final Integration
    
   
    Tx_features = []
    for st in St_vectors:
        Tx = np.concatenate([st, Ek])
        Tx_features.append(Tx)
    
    Tx_features = np.array(Tx_features)
    
    # 4b. Integrate Tx with multi-source operational features (Tc and Td)
    # Reshape operational features to column vectors for concatenation
    Tc_col = Tc_features.reshape(-1, 1)
    Td_col = Td_features.reshape(-1, 1)
    
    final_integrated_features = np.concatenate([Tc_col, Td_col, Tx_features], axis=1)

    
    # 5. Output Results
    
    print("\n" + "="*60)
    print("Final Architecture Integration Summary")
    print("="*60)
    print(f"1. Operational Features : Tc (Long-term) shape {Tc_col.shape}, Td (Short-term) shape {Td_col.shape}")
    print(f"2. Knowledge Emb (Ek)   : TransR derived, shape ({len(Ek)},)")
    print(f"3. State Prob (St)      : CRF derived, shape (4,)")
    print(f"4. Knowledge Feat (Tx)  : [St, Ek] shape {Tx_features.shape}")
    print(f"5. Final Integrated     : [Tc, Td, Tx] shape {final_integrated_features.shape}")
    
    # Preview as DataFrame
    columns = ["Long_term_Tc", "Short_term_Td"] + \
              [f"State_P{i+1}" for i in range(4)] + \
              [f"TransR_Ek_{i+1}" for i in range(len(Ek))]
              
    df_final = pd.DataFrame(final_integrated_features, columns=columns)
    print("\nSample of integrated dataset:")
    print(df_final.head(5).round(4))
