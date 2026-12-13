# AG News | Clasificación automática de noticias

**Data Science III · Coderhouse · Preentrega 1 — Pipeline de entrenamiento, validación y clasificador base**

## Objetivo

Implementar una infraestructura reproducible para entrenar y validar un clasificador de noticias en PyTorch. Este checkpoint establece una línea base para comparar futuros modelos de NLP, sin utilizar todavía embeddings entrenables ni Transformers.

## Datos y metodología

AG News contiene 120.000 noticias de entrenamiento y 7.600 de test. Las cuatro categorías son World, Sports, Business y Sci/Tech. Se utiliza exclusivamente el conjunto original de entrenamiento: 96.000 ejemplos para aprender y 24.000 para validación mediante partición estratificada (semilla 42). El conjunto oficial de test se reserva para el cierre del proyecto. Se ajusta TF-IDF exclusivamente con el subconjunto de entrenamiento y se transforma la validación con ese mismo vocabulario, evitando fuga de información. Véase [fuente de datos](data/README.md).

## Arquitectura e hiperparámetros

| Componente | Configuración inicial |
|---|---|
| Representación | TF-IDF, hasta 10.000 características |
| Modelo | `nn.Module`: Linear → ReLU → Linear |
| Dimensiones | vocabulario → 64 → 4 logits |
| Función de pérdida | `nn.CrossEntropyLoss` (sin softmax explícito) |
| Optimizador | Adam |
| Learning rate | 0,001 |
| Batch size | 256 |
| Épocas | 6 |
| Semilla | 42 |
| Dispositivo | CUDA → MPS → CPU |

El learning rate inicial de 0,001 es un punto de partida razonable para Adam; no constituye una búsqueda de hiperparámetros. Se registran loss y accuracy de entrenamiento y validación por época, ponderadas por cantidad de ejemplos. Se fijan semillas; la reproducibilidad exacta entre hardware o versiones diferentes no está garantizada.

## Estructura

```text
src/               # Datos, modelo, motor de entrenamiento y punto de entrada
  data.py
  model.py
  engine.py
  train.py
data/              # Fuente y almacenamiento local de datos
reports/           # Métricas, configuración y curvas del experimento
tests/             # Pruebas unitarias (sin red)
README.md
requirements.txt
```

## Ejecución

Python 3.11 o 3.12 recomendado. Experimento validado en Python 3.14.7. Desde la raíz del repositorio:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.train --update-readme
```

En Linux/macOS utilizar `.venv/bin/python` en lugar de la ruta de Windows. La primera ejecución real requiere Internet para descargar el CSV (o una copia local verificada). El script detecta automáticamente CUDA/MPS/CPU. Para una GPU CUDA, instalar la distribución de PyTorch compatible con el equipo según https://pytorch.org/get-started/locally/ si la instalación estándar no la detecta.

Para una prueba rápida sin conexión, `python -m src.train --smoke --epochs 5 --batch-size 32`. Es un conjunto artificial para probar la infraestructura, no una medición de AG News y no actualiza este README.

## Entrenamiento y validación

Por cada batch: `zero_grad()` → forward → loss → `backward()` → `Adam.step()`. En validación se usa `model.eval()` y `torch.no_grad()` sin actualización de parámetros. Las etiquetas son enteros de 0 a 3 y las predicciones se obtienen mediante `argmax` sobre los logits.

## Resultados del checkpoint

<!-- RESULTS_START -->

PyTorch: `2.10.0+cpu` · Dispositivo: `cpu` · Learning rate: `0.001`.

| Época | Train loss | Train accuracy | Val loss | Val accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.5661 | 86.34% | 0.2817 | 91.27% |
| 2 | 0.2430 | 92.27% | 0.2476 | 91.77% |
| 3 | 0.2017 | 93.34% | 0.2423 | 91.75% |
| 4 | 0.1768 | 94.06% | 0.2446 | 91.66% |
| 5 | 0.1585 | 94.66% | 0.2507 | 91.52% |
| 6 | 0.1432 | 95.09% | 0.2606 | 91.30% |

La pérdida de entrenamiento disminuyó entre la primera y la última época (0.5661 → 0.1432). La pérdida de validación disminuyó (0.2817 → 0.2606). La menor pérdida de validación se registró en la época 3.

La comparación de ambas curvas permite identificar señales de sobreajuste, sin concluir generalización sobre el test reservado. Los resultados corresponden a AG News y no a la prueba sintética.

![Curvas de entrenamiento y validación](reports/ag_news/learning_curves.png)

Evidencia: [métricas CSV](reports/ag_news/metrics.csv) · [configuración JSON](reports/ag_news/run.json).

<!-- RESULTS_END -->


## Interpretación del experimento inicial

Experimento del 11/12/2026:

- Mejor accuracy de validación: 91,775% (22.026 de 24.000 noticias), en la segunda época.
- Menor pérdida de validación: 0,2423, en la tercera época.
- Reducción de la pérdida de entrenamiento: 74,71%.
- Brecha final de accuracy: 3,79 puntos porcentuales.

A partir de la cuarta época aumenta la pérdida de
validación mientras disminuye la de entrenamiento,
lo que indica sobreajuste incipiente.

Se conserva el experimento completo como línea base
para futuras comparaciones. No se realizó ajuste de
hiperparámetros ni evaluación sobre el test oficial.

## Referencias

- Zhang, X., Zhao, J., & LeCun, Y. (2015). Character-level Convolutional Networks for Text Classification. https://arxiv.org/abs/1509.01626
- AG News: https://huggingface.co/datasets/fancyzhx/ag_news
- PyTorch, optimización: https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html

## Alcance

Esta entrega se limita a la línea base y el ciclo de entrenamiento. No incluye evaluación final, ajuste fino, modelos generativos ni despliegue. No se incluyen noticias brutas en el repositorio.


## Checkpoint 03 - TF-IDF

[Preentrega 3](checkpoint_03/README.md) | [Resultados](checkpoint_03/reports/RESULTADOS.md).
