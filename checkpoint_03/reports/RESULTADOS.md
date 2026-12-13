# Resultados — Checkpoint 3

## Selección interna (solo train)

| Experimento | max_features | n-gramas | F1 macro CV | Desv. F1 | Accuracy CV |
|---|---:|---|---:|---:|---:|
| E01 | 5000 | 1,1 | 0.8845 | 0.0087 | 0.8849 |
| E02 | 5000 | 1,2 | 0.8829 | 0.0103 | 0.8832 |
| E03 | 10000 | 1,1 | 0.8838 | 0.0077 | 0.8842 |
| E04 | 10000 | 1,2 | 0.8862 | 0.0089 | 0.8865 |
| E05 | 20000 | 1,1 | 0.8828 | 0.0071 | 0.8832 |
| E06 | 20000 | 1,2 | 0.8855 | 0.0078 | 0.8859 |

Configuración seleccionada antes de evaluar el test: **E04**, max_features=10000, ngram_range=(1,2). Vocabulario efectivo: 10000.

![Comparación CV](cv_experiments.png)

## Evaluación sobre test oficial

Accuracy: **89.1500%** · F1 macro: **0.8915**.

| Clase | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| World | 0.9091 | 0.8800 | 0.8943 | 500 |
| Sports | 0.9507 | 0.9640 | 0.9573 | 500 |
| Business | 0.8466 | 0.8500 | 0.8483 | 500 |
| Sci_Tech | 0.8600 | 0.8720 | 0.8659 | 500 |
| macro avg | 0.8916 | 0.8915 | 0.8915 | 2000 |
| weighted avg | 0.8916 | 0.8915 | 0.8915 | 2000 |

![Matriz de confusión](confusion_matrix.png)

## Análisis de errores

La clase con menor F1 es **Business** (0.8483); le sigue Sci_Tech (0.8659). La clase con menor recall es **Business**.

Confusiones direccionales más frecuentes (real → predicción):
- Sci_Tech → Business: 44 documentos.
- Business → Sci_Tech: 44 documentos.
- World → Business: 28 documentos.

La matriz describe errores, no prueba por sí sola su causa. La superposición de temas y el vocabulario compartido son hipótesis que requieren análisis adicional. El test se usa para reportar rendimiento, no para cambiar parámetros. No se compara directamente con el MLP de M1, entrenado sobre otra muestra.

Evidencia: [CV CSV](cv_experiments.csv) · [Reporte CSV](classification_report.csv) · [Matriz CSV](confusion_matrix.csv) · [Configuración](run.json).
