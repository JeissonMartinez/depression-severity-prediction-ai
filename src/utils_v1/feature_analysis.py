import json
import pandas as pd
from collections import Counter

def analyze_feature_consensus(json_path, threshold=4):
    """
    Analiza qué features se repiten entre los distintos selectores.
    Retorna un diccionario con el 'Consensus Set' para binario y multiclase.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    consensus_results = {}
    
    # Selectores a considerar (ignoramos 'correlation_filter' si queremos solo selectores "inteligentes")
    # Opcional: incluir o excluir 'correlation_filter'. Aquí lo excluimos para ser más rigurosos.
    valid_selectors = ['lasso', 'rfe', 'sfs', 'boruta', 'genetic']
    
    print(f"\n--- ANÁLISIS DE CONSENSO (Umbral >= {threshold} selectores) ---")
    
    for problem_type in ['binary', 'multiclass']:
        all_features = []
        selector_counts = {}
        
        # Recolectar todas las features seleccionadas
        for selector in valid_selectors:
            if selector in data[problem_type]:
                feats = data[problem_type][selector]['features']
                all_features.extend(feats)
                selector_counts[selector] = len(feats)
        
        # Contar frecuencia
        counts = Counter(all_features)
        
        # Filtrar por umbral
        consensus_feats = [feat for feat, count in counts.items() if count >= threshold]
        
        consensus_results[problem_type] = consensus_feats
        
        print(f"\n[{problem_type.upper()}]")
        print(f"  Total features únicas propuestas: {len(counts)}")
        print(f"  Features de Consenso (en >= {threshold} modelos): {len(consensus_feats)}")
        if len(consensus_feats) > 0:
            print(f"  Top Features: {consensus_feats[:5]} ...")
            
    return consensus_results