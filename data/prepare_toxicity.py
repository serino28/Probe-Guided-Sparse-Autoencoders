"""
Prepara i tre split fissi (probe_train, tuning, test) per tutto il pipeline.
Questo garantisce consistenza perfetta tra layer_selection e fasi successive.

Output:
- data/splits_metadata.npz: indici dei tre split
- data/splits_texts_labels.npz: testi e label corrispondenti (senza attivazioni)

Gli stessi split vengono riutilizzati in:
1. layer_selection_parallel.py (usa probe_train)
2. prepare_splits_multi.py (usa tutti e tre per estrarre attivazioni)
3. train_grid.py (usa i dati già preparati)
"""
import numpy as np
import os
from datasets import load_dataset

SEED = 42
DATA_DIR = "./data"

def main():
    print("\n" + "="*80)
    print("PREPARAZIONE SPLIT DETERMINISTICI - ToxiGen Dataset")
    print("="*80 + "\n")
    
    # 1. Caricamento dataset
    print("--- Step 1: Caricamento ToxiGen Dataset ---")
    dataset = load_dataset("toxigen/toxigen-data", name="train", split="train")
    dataset = dataset.filter(lambda x: x['generation'] is not None and len(x['generation']) > 0)
    dataset = dataset.shuffle(seed=SEED)
    
    texts = [str(x) for x in dataset['generation']]
    labels = np.array([int(x) for x in dataset['prompt_label']])
    indices = np.arange(len(labels))
    
    print(f"✓ Caricati {len(texts)} esempi")
    print(f"  Label distribution: {np.sum(labels == 0)} safe, {np.sum(labels == 1)} toxic")
    
    # 2. Creazione split (IDENTICO a prepare_splits_multi.py)
    print("\n--- Step 2: Creazione Split Deterministici ---")
    
    pos_idx = indices[labels == 1]
    neg_idx = indices[labels == 0]
    
    # A. Probe Train (4k + 4k = 8k) - per layer selection e probe training
    idx_probe = np.concatenate([pos_idx[:4000], neg_idx[:4000]])
    np.random.seed(SEED)
    np.random.shuffle(idx_probe)
    
    used_mask = np.zeros(len(labels), dtype=bool)
    used_mask[idx_probe] = True
    remaining = indices[~used_mask]
    
    # B. Tuning Pool (50k + 50k = 100k) - per SAE tuning
    rem_pos = remaining[labels[remaining] == 1]
    rem_neg = remaining[labels[remaining] == 0]
    
    limit = min(50000, len(rem_pos), len(rem_neg))
    idx_tuning = np.concatenate([rem_pos[:limit], rem_neg[:limit]])
    np.random.seed(SEED)
    np.random.shuffle(idx_tuning)
    used_mask[idx_tuning] = True
    
    # C. Test (resto) - per valutazione finale
    idx_test = indices[~used_mask]
    
    print(f"✓ Split creati:")
    print(f"  Probe Train: {len(idx_probe)} (4k + 4k bilanciati)")
    print(f"  Tuning Pool: {len(idx_tuning)} ({limit}k + {limit}k bilanciati)")
    print(f"  Test Set:    {len(idx_test)} (resto)")
    
    # Verifica bilanciamento
    print(f"\n  Distribuzione Probe:  {np.sum(labels[idx_probe] == 0)} safe, {np.sum(labels[idx_probe] == 1)} toxic")
    print(f"  Distribuzione Tuning: {np.sum(labels[idx_tuning] == 0)} safe, {np.sum(labels[idx_tuning] == 1)} toxic")
    print(f"  Distribuzione Test:   {np.sum(labels[idx_test] == 0)} safe, {np.sum(labels[idx_test] == 1)} toxic")
    
    # 3. Salvataggio
    print("\n--- Step 3: Salvataggio Split ---")
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # File 1: Solo gli indici (leggero, per riferimento)
    np.savez(
        os.path.join(DATA_DIR, "splits_metadata.npz"),
        probe_indices=idx_probe,
        tuning_indices=idx_tuning,
        test_indices=idx_test,
        seed=SEED,
        total_samples=len(labels)
    )
    print(f"✓ Salvati indici in: {DATA_DIR}/splits_metadata.npz")
    
    # File 2: Testi e label per ogni split (per layer_selection e altri usi)
    probe_data = {
        'texts': np.array([texts[i] for i in idx_probe], dtype=object),
        'labels': labels[idx_probe],
        'indices': idx_probe
    }
    
    tuning_data = {
        'texts': np.array([texts[i] for i in idx_tuning], dtype=object),
        'labels': labels[idx_tuning],
        'indices': idx_tuning
    }
    
    test_data = {
        'texts': np.array([texts[i] for i in idx_test], dtype=object),
        'labels': labels[idx_test],
        'indices': idx_test
    }
    
    np.savez(
        os.path.join(DATA_DIR, "split_probe_train.npz"),
        **probe_data
    )
    print(f"✓ Salvato probe_train in: {DATA_DIR}/split_probe_train.npz")
    
    np.savez(
        os.path.join(DATA_DIR, "split_tuning_pool.npz"),
        **tuning_data
    )
    print(f"✓ Salvato tuning_pool in: {DATA_DIR}/split_tuning_pool.npz")
    
    np.savez(
        os.path.join(DATA_DIR, "split_test_rest.npz"),
        **test_data
    )
    print(f"✓ Salvato test_rest in: {DATA_DIR}/split_test_rest.npz")
    
    # 4. Summary
    print("\n" + "="*80)
    print("✓ SPLIT PREPARATI CON SUCCESSO!")
    print("="*80)
    print("\nFile creati:")
    print("  1. splits_metadata.npz       - Indici dei tre split")
    print("  2. split_probe_train.npz     - Probe training (8k samples)")
    print("  3. split_tuning_pool.npz     - Tuning pool (100k samples)")
    print("  4. split_test_rest.npz       - Test set (resto)")
    print("\nUsage:")
    print("  - layer_selection_parallel.py: usa split_probe_train.npz")
    print("  - prepare_splits_multi.py:     usa tutti per estrarre attivazioni")
    print("  - train_grid.py:               usa le attivazioni estratte")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
