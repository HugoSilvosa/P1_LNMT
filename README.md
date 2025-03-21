# Practica1-LNMT

Analizador sintáctico de dependencias basados en transiciones.

Arc-Eager Parsing

## Manual de usuario

Para ejecutar el procesamiento de los archivos, así como la creación, el entrenamiento y
evaluación del modelo será necesario ejecutar el siguiente comando, que ya se
encarga de realizar todas las operaciones necesarias para la ejecución de la práctica:

```
python main.py <orden>
```

Siendo los valores válidos de orden de características los valores númericos **1, 2 o 3** (primer,
segundo y tercer orden).

En todo caso, si se tienen un archivo gold y un archivo con los outputs (postprocesados) se
puede usar el archivo `evaluate.py` para evaluar los resultados:

```
python evaluate.py <gold.conllu> <output_postprocessed.conllu>
```

También, para ver como funcionan las implementaciones de state_to_feats para la extrac-
ción de características de primer, segundo y tercer orden, se puede usar el archivo `state_to_feats.py`
y visualizar como se crean las nuevas combinaciones.

Se incluye también un archivo requirements.txt con el entorno usado para los resulta-
dos obtenidos.

## Resultados

| Modelo   | Orden 1 UAS ± SD  | Orden 1 LAS ± SD  | Orden 2 UAS ± SD | Orden 2 LAS ± SD | Orden 3 UAS ± SD | Orden 3 LAS ± SD |
| -------- | ------------------ | ------------------ | ----------------- | ----------------- | ----------------- | ----------------- |
| Modelo 1 | 66.20 ± 1.04      | 58.55 ± 1.01      | 37.97 ± 3.62     | 29.31 ± 3.20     | 39.30 ± 14.57    | 29.30 ± 12.50    |
| Modelo 2 | **74.32** ± 0.85 | **67.23** ± 0.88 | 71.10 ± 4.22     | 62.64 ± 4.87     | 73.77 ± 1.73     | 65.25 ± 2.76     |
