import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_imputation_comparison(df_before, df_after, features_list, n_features=5):
    """
    Grafica la distribución de features antes y después de la imputación Nivel 2.
    
    Parameters:
    -----------
    df_before : DataFrame
        Dataset antes de imputación (df_imputed)
    df_after : DataFrame
        Dataset después de imputación (df_imputed_2)
    features_list : list
        Lista de features a graficar
    n_features : int
        Número de features a mostrar (por defecto 5)
    """
    
    # Limitar al número de features solicitado
    features_to_plot = features_list[:n_features]
    
    # Crear figura con subplots (n_features filas, 2 columnas)
    fig, axes = plt.subplots(n_features, 2, figsize=(14, 4*n_features))
    
    # Si solo hay 1 feature, axes no es 2D
    if n_features == 1:
        axes = axes.reshape(1, -1)
    
    for idx, feature in enumerate(features_to_plot):
        # Gráfico ANTES (izquierda)
        ax_before = axes[idx, 0]
        data_before = df_before[feature].dropna()
        ax_before.hist(data_before, bins=30, color='coral', edgecolor='black', alpha=0.7)
        ax_before.set_title(f'{feature}\n(ANTES)\nn={len(data_before)}', fontsize=10, fontweight='bold')
        ax_before.set_xlabel('Valor')
        ax_before.set_ylabel('Frecuencia')
        ax_before.grid(axis='y', alpha=0.3)
        
        # Gráfico DESPUÉS (derecha)
        ax_after = axes[idx, 1]
        data_after = df_after[feature].dropna()
        ax_after.hist(data_after, bins=30, color='lightblue', edgecolor='black', alpha=0.7)
        ax_after.set_title(f'{feature}\n(DESPUÉS)\nn={len(data_after)}', fontsize=10, fontweight='bold')
        ax_after.set_xlabel('Valor')
        ax_after.set_ylabel('Frecuencia')
        ax_after.grid(axis='y', alpha=0.3)
        
        # Alinear los ejes X para mejor comparación
        x_min = min(data_before.min(), data_after.min())
        x_max = max(data_before.max(), data_after.max())
        ax_before.set_xlim(x_min, x_max)
        ax_after.set_xlim(x_min, x_max)
    
    plt.tight_layout()
    plt.show()


def graficar_crosstab_apilada(df, col_x, col_y, titulo=None, xlabel=None, ylabel='Proporción de la Muestra', etiquetas_x=None):
    """
    Genera un gráfico de barras apiladas normalizado al 100% (crosstab).
    
    Parámetros:
    - df: DataFrame de pandas.
    - col_x: Nombre de la columna para el eje X (variable independiente).
    - col_y: Nombre de la columna para las barras apiladas (variable dependiente/target).
    - titulo: Título del gráfico.
    - xlabel: Etiqueta del eje X.
    - ylabel: Etiqueta del eje Y (por defecto 'Proporción de la Muestra').
    - etiquetas_x: Lista o dict para renombrar los ticks del eje X.
    """
    
    # 1. Crear la tabla de contingencia normalizada
    ct = pd.crosstab(df[col_x], df[col_y], normalize='index')

    # 2. Configurar la visualización básica
    ax = ct.plot(kind='bar', 
                 stacked=True, 
                 figsize=(8, 5), 
                 colormap='viridis_r',
                 edgecolor='white')

    # 3. Personalización dinámica
    if titulo:
        plt.title(titulo)
    
    if xlabel:
        plt.xlabel(xlabel)
    else:
        plt.xlabel(col_x) # Usa el nombre de la columna si no se da un label
        
    plt.ylabel(ylabel)
    
    # Configurar leyenda
    plt.legend(title=col_y, bbox_to_anchor=(1.05, 1), loc='upper left')

    # 4. Manejo de etiquetas del eje X (Ticks personalizados)
    if etiquetas_x:
        # Asumimos que el orden de los ticks coincide con el índice de la crosstab
        plt.xticks(ticks=range(len(ct.index)), labels=etiquetas_x, rotation=0)
    else:
        plt.xticks(rotation=0)

    # 5. Detalles finales
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    plt.show()


def graficar_feature_con_targets(df, feature, label_x, log_scale=False):
    """
    Genera una figura con 2 subplots comparando una feature contra y_multi y y_bin.
    
    Parámetros:
    - df: DataFrame con los datos.
    - feature: Nombre de la columna a analizar (ej. 'sex', 'money').
    - label_x: Texto descriptivo para el eje X.
    - log_scale: Booleano (True/False) para activar escala logarítmica en el eje Y.
    """
    
    # Crear el lienzo con 2 subplots
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
    
    # Lista de variables objetivo fijas según tu patrón
    targets = ['y_multi', 'y_bin']
    
    for i, target in enumerate(targets):
        ax = axs[i]
        
        # Generar el countplot
        sns.countplot(x=feature, hue=target, data=df, ax=ax)
        
        # Configuración de títulos y ejes
        ax.set_title(f'Comparación de {feature} con {target}')
        ax.set_xlabel(label_x)
        ax.set_ylabel('Frecuencia')
        
        # Aplicar escala logarítmica si se solicita
        if log_scale:
            ax.set_yscale('log')
            
    plt.tight_layout()
    plt.show()