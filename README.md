# Procesamiento de Lenguaje Natural 2 (PLN2)

## TP1 – TinyGPT + Mixture of Experts (MoE)

Autor: José Pérez

### Descripción general

Este proyecto implementa una versión reducida de un modelo tipo GPT, entrenado desde cero sobre un corpus pequeño. El trabajo incluye dos variantes del modelo:

TinyGPT base – arquitectura Transformer mínima basada en atención causal.

TinyGPT-MoE – variante que reemplaza la red feed-forward tradicional por un Mixture of Experts (MoE), donde múltiples expertos MLP procesan en paralelo y un mecanismo de enrutamiento decide cómo combinar sus salidas.

El objetivo principal del TP es explorar cómo los distintos componentes, las estrategias de decodificación y los patrones de atención afectan la calidad del texto generado y el comportamiento interno del modelo.

### Contenidos del trabajo
- Entrenamiento del modelo TinyGPT:
  * Implementación del ciclo de entrenamiento completo.
  * Optimización por AdamW, scheduler y early stopping.
  * Cálculo de pérdida y perplexity.
  * Registro de métricas en training_history.json.
  * Gráficos de pérdida y perplexity para análisis posterior.

- Implementación del módulo MoE

  * Definición de Expert (experto MLP), Gate (proyección lineal + softmax), MoELayer (combinación ponderada de expertos), MoEFFN (reemplazo de la feed-forward estándar).

  * Integración de MoE en cada bloque Transformer.

  * Entrenamiento completo del modelo MoE y comparación cuantitativa con TinyGPT estándar.

- Generación con múltiples estrategias de decodificación

  * La función generateV2 incorpora: Decodificación greedy, Muestreo por temperatura, Top-k sampling, Nucleus sampling (top-p). Se comparan los resultados generativos para un mismo prompt con cada método.

- Visualización de atención

  * Se implementa visualize_attention, que: 
    * Extrae los mapas de atención por capa y canal de atención.
    * Permite comparar cómo varían estos patrones entre TinyGPT estándar y MoE.
    * Facilita interpretar la dinámica interna de los modelos.

### Principales resultados

El modelo TinyGPT estándar converge de forma estable, pero muestra limitaciones generativas bajo decodificación determinista.

La incorporación del MoE reduce la pérdida de validación y la perplexity, evidenciando una mejora en la capacidad de modelado del lenguaje.

En las generaciones, el MoE produce textos más coherentes y variados, manteniendo el estilo del corpus incluso bajo ajustes de temperatura, top-k y top-p.

Los mapas de atención muestran que el MoE desarrolla patrones más heterogéneos, lo que sugiere mayor especialización interna.

### Cómo ejecutar el proyecto

Tener previamente instalado el gestor de paquetes uv

1. Ejecutar en consola:

  ```cmd
   uv sync 
  ```

2. Abrir la notebook TinyGPT_es.ipynb.

3. Entrenar el modelo deseado:

  ```python
    trainer.train_model_v2(...)
  ```

4. Generar texto:

  ```python
    generateV2("To be", model=model_moe, temperature=0.7)
  ```

5. Visualizar atención:

  ```python
    visualize_attention(model_moe, "To be")
  ```

### Conclusión

El trabajo evidencia que incluso en modelos de tamaño reducido, la incorporación de un Mixture of Experts mejora la capacidad del modelo para capturar dependencias del lenguaje y generar texto más coherente. Las estrategias de decodificación permiten controlar el equilibrio entre diversidad y coherencia, mientras que la visualización de atención aporta información útil para interpretar cómo evoluciona la estructura interna del modelo durante el entrenamiento.