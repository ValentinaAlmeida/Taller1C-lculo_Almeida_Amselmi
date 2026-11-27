"""
modulo1_absorcion.py  (Parte 1 del taller)
Suma ingenua (la que acumula error a propósito) y valores de referencia.
"""
import itertools
import math
from decimal import Decimal, getcontext

import numpy as np

from utilidades import castear


def suma_ingenua(S0, epsilons, dtype=np.float64):
    """
    Acumula secuencialmente en un bucle for, partiendo de total = dtype(S0).
    Todas las operaciones se mantienen en 'dtype'. No usa np.sum().
    """
    eps = castear(epsilons, dtype)      # mismas ε, ya en el tipo del experimento
    total = dtype(S0)
    for e in eps:                       # e es un escalar de tipo 'dtype'
        total = dtype(total + e)        # dtype(...) fuerza el tipo en cada paso
    return total


def suma_referencia(S0, epsilons, dtype=np.float64):
    """
    Referencia de alta precisión con math.fsum (suma exacta, un solo redondeo).
    Se castea primero al 'dtype' del experimento: así la referencia usa
    exactamente los mismos números que sumó la versión ingenua.
    """
    eps = castear(epsilons, dtype)
    return math.fsum(itertools.chain([float(dtype(S0))], eps.tolist()))


def suma_referencia_decimal(S0, epsilons, dtype=np.float64, precision=60):
    """
    Segunda referencia, independiente de fsum, con aritmética decimal.
    Decimal(float) representa el float EXACTO, y con 60 dígitos la suma es exacta.
    Más lenta que fsum: sirve para validar, no para el barrido completo.
    """
    getcontext().prec = precision
    eps = castear(epsilons, dtype)
    total = Decimal(float(dtype(S0)))
    for e in eps.tolist():
        total += Decimal(e)
    return total


# ---------------------------------------------------------------
# Autoprueba: python modulo1_absorcion.py
# ---------------------------------------------------------------
if __name__ == "__main__":
    # Prueba del ejemplo de Kahan: en float32, 1e8 + diez veces 1.0
    uno = np.ones(10)
    r = suma_ingenua(1e8, uno, np.float32)
    assert r == np.float32(1e8) and r.dtype == np.float32   # se pierden los 10
    assert suma_referencia(1e8, uno, np.float32) == 1e8 + 10

    # fsum vs decimal sobre un tramo de datos reales
    from utilidades import generar_micro_transacciones
    eps = generar_micro_transacciones(100_000)
    for dt, S0 in ((np.float64, 1e12), (np.float32, 1e6)):
        ref_f = suma_referencia(S0, eps, dt)
        ref_d = suma_referencia_decimal(S0, eps, dt)
        dif = abs(Decimal(ref_f) - ref_d)
        print(dt.__name__, "| fsum:", ref_f, "| |fsum - decimal| =", float(dif))
        assert dif < Decimal("1e-3")   # coinciden hasta el redondeo final a float64
    print("Pruebas del módulo 1 pasaron.")
