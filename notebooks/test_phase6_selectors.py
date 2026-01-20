"""
Script de prueba para Fase 6: Selección parametrizable de selectores

Prueba diferentes combinaciones:
1. Grupos predefinidos: 'fast', 'medium', 'slow', 'all'
2. Lista personalizada
3. Exclusión de selectores
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
from src.utils_selectors import DepressionFeaturePipeline

# Cargar datos (ajustar rutas según tu workspace)
df = pd.read_csv('../data/data_imputed_nivel2_knn.csv')
dictionary_df = pd.read_csv('../data/DictionaryFeatures_detailed.csv')

print("=" * 80)
print("FASE 6: PRUEBA DE SELECCIÓN PARAMETRIZABLE DE SELECTORES")
print("=" * 80)

# ============================================================================
# TEST 1: Consultar selectores disponibles
# ============================================================================
print("\n[TEST 1] Consultando selectores disponibles...")
pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="test_info", verbose=False)

print("\nGrupo 'fast':", pipeline.get_available_selectors('fast'))
print("Grupo 'medium':", pipeline.get_available_selectors('medium'))
print("Grupo 'slow':", pipeline.get_available_selectors('slow'))
print("Todos:", len(pipeline.get_available_selectors()), "selectores")

# ============================================================================
# TEST 2: Ejecutar solo grupo 'fast'
# ============================================================================
print("\n[TEST 2] Ejecutando solo grupo 'fast'...")
pipeline2 = DepressionFeaturePipeline(dictionary_df, experiment_name="test_fast", verbose=True)
results_fast = pipeline2.run_competition(
    df, 
    target_col='target_binary_risk', 
    group_col='id_participant',
    selectors='fast'
)
print(f"\nResultados (fast): {len(results_fast)} selectores ejecutados")
print(results_fast[['n_features', 'linear_f1', 'rf_f1']].round(3))

# ============================================================================
# TEST 3: Lista personalizada
# ============================================================================
print("\n[TEST 3] Ejecutando lista personalizada...")
pipeline3 = DepressionFeaturePipeline(dictionary_df, experiment_name="test_custom", verbose=True)
results_custom = pipeline3.run_competition(
    df, 
    target_col='target_binary_risk', 
    group_col='id_participant',
    selectors=['Lasso (L1)', 'SelectKBest (Mutual Info)', 'Tree Importance (Mean)']
)
print(f"\nResultados (custom): {len(results_custom)} selectores ejecutados")
print(results_custom[['n_features', 'linear_f1', 'rf_f1']].round(3))

# ============================================================================
# TEST 4: Exclusión de selectores
# ============================================================================
print("\n[TEST 4] Ejecutando todos menos lentos...")
pipeline4 = DepressionFeaturePipeline(dictionary_df, experiment_name="test_exclude", verbose=True)
results_exclude = pipeline4.run_competition(
    df, 
    target_col='target_binary_risk', 
    group_col='id_participant',
    selectors='all',
    exclude_selectors=['Genetic Algorithm', 'Boruta', 'SFS (LogisticRegression)']
)
print(f"\nResultados (exclude): {len(results_exclude)} selectores ejecutados")
print(results_exclude[['n_features', 'linear_f1', 'rf_f1']].round(3))

# ============================================================================
# TEST 5: Grupo 'medium'
# ============================================================================
print("\n[TEST 5] Ejecutando grupo 'medium'...")
pipeline5 = DepressionFeaturePipeline(dictionary_df, experiment_name="test_medium", verbose=True)
results_medium = pipeline5.run_competition(
    df, 
    target_col='target_binary_risk', 
    group_col='id_participant',
    selectors='medium'
)
print(f"\nResultados (medium): {len(results_medium)} selectores ejecutados")
print(results_medium[['n_features', 'linear_f1', 'rf_f1']].round(3))

print("\n" + "=" * 80)
print("TODOS LOS TESTS COMPLETADOS")
print("=" * 80)
