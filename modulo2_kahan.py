"""
modulo2_kahan.py  (Parte 2 del taller)
Suma compensada de Kahan, comparación con np.sum() y barrido del error vs N.
"""
import itertools
import math
import time

import numpy as np

from modulo1_absorcion import suma_ingenua, suma_referencia
from utilidades import castear, error_abs, resumen_error


# ---------------------------------------------------------------
# 1. Suma de Kahan
# ---------------------------------------------------------------
def suma_kahan(S0, epsilons, dtype=np.float64):
    """
    Suma compensada de Kahan. 'c' guarda lo que se perdió en el paso anterior
    y se reinyecta en el siguiente. Todas las variables son de tipo 'dtype'.
    """
    eps = castear(epsilons, dtype)
    suma = dtype(S0)
    c = dtype(0)
    for e in eps:
        y = dtype(e - c)              # ε corregida con lo que se perdió antes
        t = dtype(suma + y)           # aquí se pierde precisión (suma es grande)
        c = dtype(dtype(t - suma) - y)  # lo que realmente se sumó, menos lo que quería sumar
        suma = t
    return suma


# ---------------------------------------------------------------
# 2. np.sum() en sus dos variantes
# ---------------------------------------------------------------
def suma_np(S0, epsilons, dtype=np.float64, incluir_S0=True):
    """
    np.sum usa suma por pares (pairwise). Hay dos formas de usarla:
    - incluir_S0=True : np.sum sobre el arreglo [S0, ε1, ..., εN]
    - incluir_S0=False: dtype(S0) + np.sum(ε)  (acumulación separada)
    """
    eps = castear(epsilons, dtype)
    if incluir_S0:
        return np.sum(np.concatenate(([dtype(S0)], eps)), dtype=dtype)
    return dtype(dtype(S0) + np.sum(eps, dtype=dtype))


# ---------------------------------------------------------------
# 3. Comparación en un N fijo
# ---------------------------------------------------------------
def comparar_metodos(S0, epsilons, dtype=np.float64):
    """
    Corre los métodos sobre las mismas ε y devuelve, para cada uno,
    el resumen de errores (resumen_error) y el tiempo de ejecución.
    """
    ref = suma_referencia(S0, epsilons, dtype)
    metodos = {
        "Ingenua": lambda: suma_ingenua(S0, epsilons, dtype),
        "Kahan": lambda: suma_kahan(S0, epsilons, dtype),
        "np.sum (con S0)": lambda: suma_np(S0, epsilons, dtype, True),
        "S0 + np.sum(eps)": lambda: suma_np(S0, epsilons, dtype, False),
    }
    resultados = {}
    for nombre, f in metodos.items():
        t0 = time.perf_counter()
        valor = f()
        dt = time.perf_counter() - t0
        r = resumen_error(valor, ref, dtype)
        r["tiempo"] = dt
        resultados[nombre] = r
    return resultados


# ---------------------------------------------------------------
# 4. Barrido de N en UNA sola pasada
# ---------------------------------------------------------------
def puntos_de_control(N_max, N_min=10**3, cantidad=13):
    """N espaciados logarítmicamente entre N_min y N_max (enteros, sin repetir)."""
    pts = np.logspace(np.log10(N_min), np.log10(N_max), cantidad)
    return sorted(set(int(round(p)) for p in pts))


def _trayectoria(S0, eps, dtype, puntos, metodo):
    """Recorre eps UNA vez y guarda la suma parcial en cada punto de control."""
    suma = dtype(S0)
    c = dtype(0)
    parciales = {}
    previo = 0
    for n in puntos:
        if metodo == "ingenua":
            for e in eps[previo:n]:
                suma = dtype(suma + e)
        else:  # kahan
            for e in eps[previo:n]:
                y = dtype(e - c)
                t = dtype(suma + y)
                c = dtype(dtype(t - suma) - y)
                suma = t
        parciales[n] = suma
        previo = n
    return parciales


def barrido_errores(S0, epsilons, dtype=np.float64, puntos=None):
    """
    Error absoluto de cada método en cada N de 'puntos'.
    Ingenua y Kahan: una sola pasada. np.sum y fsum: se recalculan por prefijo
    (son vectorizados/rápidos).
    Devuelve {"N": [...], "Ingenua": [...], "Kahan": [...], "np.sum": [...]}.
    """
    eps = castear(epsilons, dtype)
    puntos = puntos or puntos_de_control(len(eps))
    ing = _trayectoria(S0, eps, dtype, puntos, "ingenua")
    kah = _trayectoria(S0, eps, dtype, puntos, "kahan")
    out = {"N": list(puntos), "Ingenua": [], "Kahan": [], "np.sum": []}
    for n in puntos:
        ref = suma_referencia(S0, eps[:n], dtype)
        out["Ingenua"].append(error_abs(ing[n], ref))
        out["Kahan"].append(error_abs(kah[n], ref))
        out["np.sum"].append(error_abs(suma_np(S0, eps[:n], dtype, True), ref))
    return out


# ---------------------------------------------------------------
# Autoprueba: python modulo2_kahan.py
# ---------------------------------------------------------------
if __name__ == "__main__":
    # Ejemplo de la conversación: float32, 1e8 + diez veces 1.0
    uno = np.ones(10)
    k = suma_kahan(1e8, uno, np.float32)
    assert k.dtype == np.float32 and k == np.float32(100000008)
    assert suma_ingenua(1e8, uno, np.float32) == np.float32(1e8)

    # Que el barrido de una pasada coincida con las funciones directas
    from utilidades import generar_micro_transacciones
    eps = generar_micro_transacciones(20_000)
    for dt, S0 in ((np.float64, 1e12), (np.float32, 1e6)):
        b = barrido_errores(S0, eps, dt, puntos=[1000, 20_000])
        ref = suma_referencia(S0, eps, dt)
        assert b["Ingenua"][-1] == error_abs(suma_ingenua(S0, eps, dt), ref)
        assert b["Kahan"][-1] == error_abs(suma_kahan(S0, eps, dt), ref)
    print("Pruebas del módulo 2 pasaron.")
