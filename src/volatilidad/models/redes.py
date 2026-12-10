"""Modelos de Deep Learning para el pronóstico de volatilidad a 1, 5 y 22 días.

Todas las redes comparten el mismo protocolo, para que las diferencias de rendimiento se
deban a la arquitectura y no al procedimiento:

- Entrada: las variables seleccionadas (ver docs/modeling/feature_engineering.md),
  escaladas solo con entrenamiento. El MLP recibe los últimos 5 días aplanados; las demás
  reciben la ventana de 60 días de mercado.
- Salida: 3 neuronas lineales, una por horizonte, en escala log(1 + vol).
- Pérdida MSE, optimizador Adam con recorte de gradiente (clipnorm) para que las colas
  pesadas no desestabilicen el entrenamiento, y early stopping sobre la pérdida de
  validación, restaurando los mejores pesos.
- Corrección del sesgo de retransformación (smearing de Duan), igual que en el HAR: el
  pronóstico se multiplica por el promedio de exp(residuo) en entrenamiento.

Arquitecturas:

| Modelo      | Idea                                                                      |
|-------------|---------------------------------------------------------------------------|
| MLP         | Red densa sobre los últimos 5 días. No ve el orden temporal.              |
| LSTM, GRU   | Recurrentes: leen la ventana día por día y mantienen un estado interno.   |
| TCN         | Convoluciones causales dilatadas: ven patrones a varias escalas de tiempo  |
|             | (1, 2, 4, 8, 16 días) con pocos parámetros.                               |
| Transformer | Atención: cada día de la ventana se compara con todos los demás.          |
| GARCH-LSTM  | Híbrido: LSTM que recibe además la volatilidad pronosticada por el GARCH.  |
"""

import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

OBJETIVOS = ["vol_1d", "vol_5d", "vol_22d"]


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    tf.random.set_seed(semilla)


# ---------------------------------------------------------------------------
# Arquitecturas. Cada constructor recibe la forma de la entrada y sus hiperparámetros.
# ---------------------------------------------------------------------------

def _compilar(entrada, salida, lr):
    modelo = keras.Model(entrada, salida)
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
                   loss="mse")
    return modelo


def ultimo_dia(x, largo):
    """Salida del último día de la secuencia: (n, largo, c) -> (n, c)."""
    return keras.layers.Flatten()(keras.layers.Cropping1D((largo - 1, 0))(x))


def _cabeza(x, unidades, dropout):
    """Capa densa final común a todas las redes: 3 salidas lineales."""
    x = keras.layers.Dense(unidades, activation="relu")(x)
    x = keras.layers.Dropout(dropout)(x)
    return keras.layers.Dense(len(OBJETIVOS))(x)


def construir_mlp(forma, capas=2, unidades=64, dropout=0.2, lr=1e-3):
    entrada = keras.layers.Input(shape=forma)
    x = entrada
    for _ in range(capas):
        x = keras.layers.Dense(unidades, activation="relu")(x)
        x = keras.layers.Dropout(dropout)(x)
    return _compilar(entrada, keras.layers.Dense(len(OBJETIVOS))(x), lr)


def construir_recurrente(forma, celda="gru", capas=1, unidades=32, dropout=0.2, lr=1e-3):
    Capa = {"gru": keras.layers.GRU, "lstm": keras.layers.LSTM}[celda]
    entrada = keras.layers.Input(shape=forma)
    x = entrada
    for i in range(capas):
        x = Capa(unidades, return_sequences=i < capas - 1)(x)
        x = keras.layers.Dropout(dropout)(x)
    return _compilar(entrada, _cabeza(x, unidades, dropout), lr)


def construir_tcn(forma, filtros=32, kernel=3, dilataciones=(1, 2, 4, 8, 16), dropout=0.2,
                  lr=1e-3):
    """Bloques residuales de convolución causal dilatada.

    Con kernel 3 y dilataciones hasta 16, el campo receptivo es 1 + 2·(1+2+4+8+16) = 63 días,
    suficiente para cubrir la ventana de 60. Se usa la salida del último día.
    """
    entrada = keras.layers.Input(shape=forma)
    x = keras.layers.Conv1D(filtros, 1)(entrada)
    for d in dilataciones:
        y = keras.layers.Conv1D(filtros, kernel, padding="causal", dilation_rate=d,
                                activation="relu")(x)
        y = keras.layers.Dropout(dropout)(y)
        y = keras.layers.Conv1D(filtros, kernel, padding="causal", dilation_rate=d,
                                activation="relu")(y)
        y = keras.layers.Dropout(dropout)(y)
        x = keras.layers.Add()([x, y])
    x = ultimo_dia(x, forma[0])
    return _compilar(entrada, _cabeza(x, filtros, dropout), lr)


class CodificacionPosicion(keras.layers.Layer):
    """Suma una posición aprendida a cada día de la ventana."""

    def __init__(self, largo, dim, **kw):
        super().__init__(**kw)
        self.largo, self.dim = largo, dim
        self.pos = keras.layers.Embedding(largo, dim)

    def call(self, x):
        return x + self.pos(tf.range(self.largo))

    def get_config(self):
        return {**super().get_config(), "largo": self.largo, "dim": self.dim}


def construir_transformer(forma, d_modelo=32, cabezas=4, capas=1, dropout=0.2, lr=1e-3):
    """Transformer encoder pequeño: con ~2.700 muestras de entrenamiento, uno grande
    sobreajusta. Resume la ventana con el último día y el promedio de todos."""
    largo = forma[0]
    entrada = keras.layers.Input(shape=forma)
    x = keras.layers.Dense(d_modelo)(entrada)
    x = CodificacionPosicion(largo, d_modelo)(x)
    for _ in range(capas):
        a = keras.layers.MultiHeadAttention(num_heads=cabezas, key_dim=d_modelo // cabezas,
                                            dropout=dropout)(x, x)
        x = keras.layers.LayerNormalization()(x + a)
        f = keras.layers.Dense(2 * d_modelo, activation="relu")(x)
        f = keras.layers.Dense(d_modelo)(keras.layers.Dropout(dropout)(f))
        x = keras.layers.LayerNormalization()(x + f)
    ultimo = ultimo_dia(x, largo)
    promedio = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Concatenate()([ultimo, promedio])
    return _compilar(entrada, _cabeza(x, d_modelo, dropout), lr)


# ---------------------------------------------------------------------------
# Catálogo: tipo de entrada, constructor y espacio de búsqueda de cada modelo
# ---------------------------------------------------------------------------

MODELOS = {
    "MLP": {
        "entrada": "X_plano",
        "construir": construir_mlp,
        "espacio": {"capas": [1, 2, 3], "unidades": [16, 32, 64, 128],
                    "dropout": [0.0, 0.2, 0.4], "lr": [1e-3, 3e-4]},
    },
    "LSTM": {
        "entrada": "X_sec",
        "construir": lambda forma, **h: construir_recurrente(forma, celda="lstm", **h),
        "espacio": {"capas": [1, 2], "unidades": [16, 32, 64],
                    "dropout": [0.2, 0.4], "lr": [1e-3, 3e-4]},
    },
    "GRU": {
        "entrada": "X_sec",
        "construir": lambda forma, **h: construir_recurrente(forma, celda="gru", **h),
        "espacio": {"capas": [1, 2], "unidades": [16, 32, 64],
                    "dropout": [0.2, 0.4], "lr": [1e-3, 3e-4]},
    },
    "TCN": {
        "entrada": "X_sec",
        "construir": construir_tcn,
        "espacio": {"filtros": [16, 32], "kernel": [3], "dropout": [0.2, 0.4],
                    "lr": [1e-3, 3e-4]},
    },
    "Transformer": {
        "entrada": "X_sec",
        "construir": construir_transformer,
        "espacio": {"d_modelo": [16, 32], "cabezas": [2, 4], "capas": [1, 2],
                    "dropout": [0.1, 0.3], "lr": [1e-3, 3e-4]},
    },
}
# El híbrido usa la misma arquitectura y espacio que la LSTM; cambia la entrada (ver
# scripts/training/main.py, que agrega la volatilidad del GARCH a las variables).
MODELOS["GARCH-LSTM"] = dict(MODELOS["LSTM"])


def muestrear_configuraciones(espacio, n, semilla):
    """`n` configuraciones distintas al azar del espacio (todas si hay menos de `n`)."""
    import itertools
    todas = [dict(zip(espacio, v)) for v in itertools.product(*espacio.values())]
    rng = random.Random(semilla)
    rng.shuffle(todas)
    return todas[:n]


# ---------------------------------------------------------------------------
# Entrenamiento y predicción
# ---------------------------------------------------------------------------

def entrenar(construir, hiper, datos, entrada, semilla, epocas=200, paciencia=15,
             lote=64):
    """Entrena una red con early stopping sobre validación. Devuelve (modelo, épocas)."""
    keras.backend.clear_session()
    fijar_semilla(semilla)
    Xe, Ye = datos["entrenamiento"][entrada], datos["entrenamiento"]["Y_log"]
    Xv, Yv = datos["validacion"][entrada], datos["validacion"]["Y_log"]
    modelo = construir(Xe.shape[1:], **hiper)
    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=paciencia,
                                           restore_best_weights=True)
    hist = modelo.fit(Xe, Ye, validation_data=(Xv, Yv), epochs=epocas, batch_size=lote,
                      callbacks=[parada], verbose=0)
    return modelo, int(np.argmin(hist.history["val_loss"]) + 1)


class Conjunto:
    """Promedio de varias redes con la misma configuración y distinta semilla.

    Promediar semillas evita que el resultado dependa de una inicialización afortunada.
    """

    def __init__(self, modelos, entrada):
        self.modelos, self.entrada = modelos, entrada

    def salida_log(self, X):
        return np.mean([m.predict(X, verbose=0) for m in self.modelos], axis=0)

    def ajustar_smearing(self, datos):
        """Factor de Duan por horizonte: promedio de exp(residuo log) en entrenamiento."""
        d = datos["entrenamiento"]
        resid = d["Y_log"] - self.salida_log(d[self.entrada])
        self.smearing_ = np.exp(resid).mean(axis=0)
        return self

    def pronosticar(self, bloque):
        """Volatilidad pronosticada en % anualizado, indexada por fecha."""
        salida = np.exp(self.salida_log(bloque[self.entrada])) * self.smearing_ - 1
        return pd.DataFrame(np.clip(salida, 0, None), index=bloque["fechas"],
                            columns=OBJETIVOS)
