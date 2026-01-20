# Fase 6: Selección Parametrizable de Selectores

## ¿Qué es esto?

La **Fase 6** permite seleccionar dinámicamente qué selectores ejecutar en cada experimento. Esto es útil para:
- **Pruebas rápidas**: Ejecutar solo selectores rápidos durante desarrollo
- **Análisis específicos**: Comparar solo ciertos selectores
- **Experimentos personalizados**: Combinar selectores según necesidad

---

## Opciones Disponibles

### 1. Grupos Predefinidos

Se organizan por **velocidad/complejidad computacional**:

| Grupo | Selectores Incluidos | Tiempo Estimado (por selector) |
|-------|---------------------|-------------------------------|
| **`fast`** | Correlation Filter, SelectKBest, Tree Importance | ~3-5 segundos |
| **`medium`** | Lasso, SVM Linear, ElasticNet, SVM RBF | ~10-30 segundos |
| **`slow`** | RFECV, SFS, Boruta, Genetic | ~60-300 segundos |
| **`all`** | Todos los selectores (12 total) | ~10-20 minutos |

### 2. Lista Personalizada

Especificar exactamente qué selectores ejecutar:

```python
selectors=['Lasso (L1)', 'RFECV (Random Forest)', 'Genetic']
```

### 3. Exclusión

Ejecutar todos **excepto** algunos:

```python
selectors='all',
exclude_selectors=['Genetic Algorithm', 'Boruta']  # Excluir los más lentos
```

---

## Ejemplos de Uso

### Ejemplo 1: Grupo 'fast' (Pruebas Rápidas)

```python
import pandas as pd
from src.utils_selectors import DepressionFeaturePipeline

# Cargar datos
df = pd.read_csv('data/data_imputed_nivel2_knn.csv')
dictionary_df = pd.read_csv('data/DictionaryFeatures_detailed.csv')

# Pipeline con solo selectores rápidos
pipeline = DepressionFeaturePipeline(
    dictionary_df, 
    experiment_name="quick_test"
)

results = pipeline.run_competition(
    df, 
    target_col='target_binary_risk', 
    group_col='id_participant',
    selectors='fast'  # ✅ Solo: Correlation, SelectKBest, Tree
)

print(results[['n_features', 'linear_f1', 'rf_f1']])
```

**Salida esperada:**
```
                                 n_features  linear_f1   rf_f1
Correlation Filter (>0.85)              112      0.652   0.648
SelectKBest (Mutual Info)                25      0.687   0.701
Tree Importance (Mean)                   52      0.695   0.712
```

---

### Ejemplo 2: Lista Personalizada

```python
# Comparar solo 3 selectores específicos
pipeline = DepressionFeaturePipeline(
    dictionary_df, 
    experiment_name="custom_comparison"
)

results = pipeline.run_competition(
    df, 
    target_col='target_binary_risk', 
    group_col='id_participant',
    selectors=[
        'Lasso (L1)',           # Regularización L1
        'RFECV (Random Forest)', # Eliminación recursiva
        'Genetic'               # Algoritmo genético
    ]
)
```

---

### Ejemplo 3: Todos menos los Lentos

```python
# Ejecutar todos excepto Genetic y Boruta (pueden tardar 5+ minutos cada uno)
pipeline = DepressionFeaturePipeline(
    dictionary_df, 
    experiment_name="no_slow_selectors"
)

results = pipeline.run_competition(
    df, 
    target_col='target_binary_risk', 
    group_col='id_participant',
    selectors='all',
    exclude_selectors=['Genetic Algorithm', 'Boruta']  # ✅ Excluir 2 selectores
)

# Resultado: 10 selectores ejecutados (12 - 2 excluidos)
```

---

### Ejemplo 4: Combinar Grupos con Exclusión

```python
# Ejecutar selectores medios pero sin SVM RBF
pipeline = DepressionFeaturePipeline(
    dictionary_df, 
    experiment_name="medium_no_svm"
)

results = pipeline.run_competition(
    df, 
    target_col='target_binary_risk', 
    group_col='id_participant',
    selectors='medium',
    exclude_selectors=['SVM RBF (Permutation)']
)

# Resultado: 3 selectores (Lasso, SVM Linear, ElasticNet)
```

---

## Consultar Selectores Disponibles

```python
# Ver qué selectores hay en cada grupo
pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="info")

print("Rápidos:", pipeline.get_available_selectors('fast'))
print("Medios:", pipeline.get_available_selectors('medium'))
print("Lentos:", pipeline.get_available_selectors('slow'))
print("Todos:", pipeline.get_available_selectors())
```

**Salida:**
```
Rápidos: ['Correlation Filter (>0.85)', 'SelectKBest (Mutual Info)', 'Tree Importance (Mean)']
Medios: ['Lasso (L1)', 'SVM Linear (L1)', 'ElasticNet (L1+L2)', 'SVM Radial (Permutation)']
Lentos: ['RFECV (Random Forest)', 'SFS (Forward)', 'Boruta', 'Genetic']
Todos: 12 selectores
```

---

## Casos de Uso Comunes

### 🚀 Durante Desarrollo (Iteraciones Rápidas)

```python
# Solo selectores rápidos para validar cambios
results = pipeline.run_competition(df, 'target_binary_risk', 'id_participant', selectors='fast')
```

### 📊 Análisis Comparativo (Paper/Tesis)

```python
# Comparar familias específicas (L1 vs L2 vs Tree)
results = pipeline.run_competition(
    df, 'target_binary_risk', 'id_participant',
    selectors=['Lasso (L1)', 'ElasticNet (L1+L2)', 'RFECV (Random Forest)']
)
```

### 🎯 Producción (Selectores Robustos)

```python
# Solo selectores lentos y robustos para modelo final
results = pipeline.run_competition(df, 'target_binary_risk', 'id_participant', selectors='slow')
```

### ⚡ Experimento Completo (Sin los Más Lentos)

```python
# Todos excepto Genetic (puede tardar 5 minutos por fold)
results = pipeline.run_competition(
    df, 'target_binary_risk', 'id_participant',
    exclude_selectors=['Genetic Algorithm']
)
```

---

## Nombres Válidos de Selectores

Puedes usar nombres **completos** o **simplificados**:

| Nombre Completo (Sistema) | Nombre Simplificado (Grupos) |
|---------------------------|------------------------------|
| `Correlation Filter (>0.85)` | `Correlation Filter` |
| `SelectKBest (Mutual Info)` | `SelectKBest (f_classif)` |
| `Tree Importance (Mean)` | `Tree Importance (RandomForest)` |
| `Lasso (L1)` | `Lasso (L1)` |
| `SVM Linear (L1)` | `SVM Linear (L1)` |
| `ElasticNet (L1+L2)` | `ElasticNet (L1+L2)` |
| `SVM Radial (Permutation)` | `SVM RBF (Permutation)` |
| `RFECV (Random Forest)` | `RFECV (RandomForest)` |
| `SFS (Forward)` | `SFS (LogisticRegression)` |
| `Boruta` | `Boruta` |
| `Genetic` | `Genetic Algorithm` |

El sistema **intenta hacer matching** automáticamente, así que ambos formatos funcionan.

---

## Ventajas de la Fase 6

✅ **Flexibilidad total**: Ejecuta solo lo que necesitas  
✅ **Ahorro de tiempo**: Evita esperar selectores lentos durante desarrollo  
✅ **Experimentos reproducibles**: Especifica exactamente qué se ejecutó  
✅ **Compatible con paralelización**: Funciona con `n_jobs`  
✅ **Backward compatible**: `selectors='all'` por defecto (comportamiento original)  

---

## Notas Importantes

1. **Validación de nombres**: Si un selector no existe, se ignora con un warning en los logs
2. **Lista vacía**: Si el filtrado resulta en 0 selectores, se retorna DataFrame vacío con error
3. **Matching flexible**: El sistema busca coincidencias parciales (ej. "Lasso" funciona para "Lasso (L1)")
4. **Logs informativos**: Antes de ejecutar, se muestra la lista de selectores filtrados

---

## Resumen de Parámetros

```python
def run_competition(
    self, 
    df, 
    target_col, 
    group_col, 
    is_multiclass=False,
    n_jobs=1,
    selectors='all',           # ✅ NUEVO: Grupo o lista personalizada
    exclude_selectors=None     # ✅ NUEVO: Lista de exclusión
):
```

| Parámetro | Tipo | Valores | Default |
|-----------|------|---------|---------|
| `selectors` | `str` o `list` | `'all'`, `'fast'`, `'medium'`, `'slow'`, o lista | `'all'` |
| `exclude_selectors` | `list` o `None` | Lista de nombres a excluir | `None` |
