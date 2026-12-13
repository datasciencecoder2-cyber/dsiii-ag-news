# AG News | Preentrega 3 — Clasificador supervisado con TF-IDF

**Norberto Sánchez · Data Science III · Coderhouse**

## Objetivo y metodología
Clasificar noticias en cuatro categorías (World, Sports, Business, Sci_Tech). Se usa la muestra de cátedra de M2: 8.000 train / 2.000 test. Se reutilizan sin cambios las reglas V2 de normalización, lematización spaCy y filtrado con conservación de negaciones. `preprocessing.py` extrae las funciones de M2; `refinement_v2.py` conserva las reglas periodísticas originales. Se verifica la reproducción de 186.034 tokens y 17.085 términos del train. No se publica el corpus bruto ni procesado.

Regresión Logística multiclase con regularización L2 por defecto, C=1, solver lbfgs y hasta 1000 iteraciones: opera sobre matrices dispersas, es un baseline interpretable y evita la complejidad de redes profundas. Naive Bayes y SVM son alternativas, no se afirma superioridad sin experimentos. TF-IDF L2 usa unigramas o unigramas+bigramas, límites de 5.000/10.000/20.000 características; sin un segundo filtrado de stop-words ni truncamiento. `max_len=32` de M2 es una referencia para modelos secuenciales, no para TF-IDF.

## Diseño experimental y prevención de fuga
Seis configuraciones, cinco folds estratificados con semilla 42. Cada Pipeline ajusta TF-IDF y clasificador únicamente en el fold de entrenamiento; la validación solo transforma y predice. El preprocesamiento lingüístico es fijo, no ajusta vocabulario ni aprende estadísticas del corpus. La elección maximiza F1 macro medio (desempate por menor desviación, menor límite de vocabulario y rango). Luego se ajusta el pipeline sobre todo train y se abre el test oficial para evaluación, sin reajustar tras conocer resultados. El test no participa en la selección. Se verifica SHA-256 de los insumos y ausencia de solapamiento textual exacto. Se reportan Accuracy, Precision, Recall, F1, support y matriz de confusión. M1 usó otra muestra: sus resultados no son directamente comparables.

## Ejecución reproducible
Descargar los archivos oficiales sin alterarlos y guardarlos juntos fuera del repositorio (por ejemplo, `ag_news`):
- [Train](https://drive.google.com/file/d/1TSlFi4d7Nu4K-FW1QFaR3MEe2cahfxxj/view)
- [Test](https://drive.google.com/file/d/18hrrgrXT6469bdOwSRhSqQvtKdcVPpYq/view)

Python 3.14.7 fue el entorno de M2. Desde `checkpoint_03`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe train.py --data-dir 'C:\ruta\ag_news'
```

El modelo lingüístico esperado es en_core_web_sm 3.8.0. Se puede reutilizar el entorno validado de M2. En Linux/macOS reemplazar la ruta de Python por `.venv/bin/python`. El procesamiento y los experimentos se ejecutan en CPU. Los tests sintéticos no estiman rendimiento sobre AG News.

## Resultados y análisis de categorías
El script genera automáticamente [RESULTADOS.md](reports/RESULTADOS.md) con las seis configuraciones, métricas por clase, matriz, categorías difíciles y principales confusiones. Los CSV y JSON en `reports/` conservan evidencia y versiones. No se modifica la entrega M1 ni se publican pesos o predicciones individuales. Los resultados reales se incorporarán tras la ejecución validada.

## Referencias
Zhang, Zhao & LeCun (2015), Character-level Convolutional Networks for Text Classification, arXiv:1509.01626. Material oficial AG News de Coderhouse. Documentación de scikit-learn: Pipeline, TfidfVectorizer, StratifiedKFold, LogisticRegression y classification_report. spaCy: en_core_web_sm.


## Resultados validados - 13/12/2026

- Accuracy test: 89.15%.
- F1 macro: 0.8914624.
- Configuracion seleccionada: E04.
- Pruebas automatizadas: 5/5 PASS.
- Scikit-learn 1.10.0 advierte sobre la futura retirada de C. Se conserva el entorno original para reproducibilidad.

[Informe completo](reports/RESULTADOS.md)
