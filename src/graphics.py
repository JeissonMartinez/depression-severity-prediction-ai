import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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