# Datos

AG News: clasificación de noticias de Zhang, Zhao y LeCun (2015). CSV de entrenamiento canónico: https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv

El script descarga `train.csv` automáticamente si no existe. Si la descarga falla, guardarlo manualmente en esta carpeta desde esa URL. No se incluyen datos brutos en GitHub. Se verifica SHA-256, 120.000 registros y 30.000 ejemplos por clase. Las etiquetas originales 1–4 se convierten a 0–3. Se unen título y descripción; se reserva 20 % estratificado para validación. El test oficial (7.600 ejemplos) no se descarga ni se utiliza en este checkpoint.

Referencia: https://huggingface.co/datasets/fancyzhx/ag_news
