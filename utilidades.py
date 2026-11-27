"""
utilidades.py
Funciones compartidas por todos los módulos del Taller 1:
datos de entrada, métricas de error y reporte del entorno.
"""
import math
import platform
import sys

import numpy as np


# ---------------------------------------------------------------
# 1. Datos de entrada
# ---------------------------------------------------------------
def generar_micro_transacciones(N=10**7, semilla=2026, bajo=1e-3, alto=1e-2):
    """Genera N micro-transacciones uniformes en [bajo, alto] (float64)."""
    np.random.seed(semilla)
    return np.random.uniform(bajo, alto, N)


def castear(epsilons, dtype):
    """
    Convierte las epsilons al tipo del experimento.
    En float32 conviene hacerlo ANTES de calcular la referencia, para que
    el error medido sea solo el de acumulación y no el de conversión.
    """
    return np.asarray(epsilons, dtype=dtype)


# ---------------------------------------------------------------
# 2. Métricas de error
#    (todo se calcula en float64 de Python: float(x) es exacto
#     para un float32, así que la métrica no añade error propio)
# ---------------------------------------------------------------
def monto_perdido(calculado, referencia):
    """Diferencia con signo: calculado - referencia (negativo = se perdió dinero)."""
    return float(calculado) - float(referencia)


def error_abs(calculado, referencia):
    """Error absoluto |calculado - referencia|."""
    return abs(monto_perdido(calculado, referencia))


def error_rel(calculado, referencia):
    """Error relativo |calculado - referencia| / |referencia|."""
    ref = float(referencia)
    if ref == 0.0:
        raise ValueError("Error relativo indefinido: la referencia es 0.")
    return error_abs(calculado, ref) / abs(ref)


def digitos_significativos(e_rel, dtype=np.float64):
    """
    Dígitos decimales correctos aproximados: -log10(error relativo).
    - Si e_rel == 0 se reporta el máximo del tipo (np.finfo(dtype).precision).
    - Nunca se reporta más que ese máximo, ni menos que 0.
    """
    maximo = np.finfo(dtype).precision
    if e_rel <= 0.0:
        return float(maximo)
    return float(min(maximo, max(0.0, -math.log10(e_rel))))



# ---------------------------------------------------------------
# 3. Resumen e impresión con formato
# ---------------------------------------------------------------
def resumen_error(calculado, referencia, dtype=np.float64):
    """Agrupa todas las métricas de una suma en un diccionario."""
    e_rel = error_rel(calculado, referencia)
    return {
        "valor": float(calculado),
        "referencia": float(referencia),
        "monto_perdido": monto_perdido(calculado, referencia),
        "error_abs": error_abs(calculado, referencia),
        "error_rel": e_rel,
        "digitos": digitos_significativos(e_rel, dtype),
    }


def encabezado(titulo, ancho=70, caracter="="):
    """Imprime un título enmarcado para separar secciones."""
    print("\n" + caracter * ancho)
    print(titulo)
    print(caracter * ancho)


def imprimir_resultado(etiqueta, resumen):
    """Imprime un resumen de resumen_error() con etiquetas claras."""
    print(f"[{etiqueta}]")
    print(f"  Valor obtenido      : {resumen['valor']:.6f}")
    print(f"  Valor de referencia : {resumen['referencia']:.6f}")
    print(f"  Monto perdido       : {resumen['monto_perdido']:+.6e}  (calculado - referencia)")
    print(f"  Error absoluto      : {resumen['error_abs']:.6e}")
    print(f"  Error relativo      : {resumen['error_rel']:.6e}")
    print(f"  Dígitos correctos   : {resumen['digitos']:.1f}")


def imprimir_tabla(filas, columnas, ancho=16):
    """
    Imprime una tabla simple. 'filas' es una lista de listas;
    los números se muestran en notación científica.
    """
    print("".join(f"{c:>{ancho}}" for c in columnas))
    print("-" * (ancho * len(columnas)))
    for fila in filas:
        celdas = [f"{v:>{ancho}.4e}" if isinstance(v, float) else f"{str(v):>{ancho}}"
                  for v in fila]
        print("".join(celdas))

# ---------------------------------------------------------------
# 4. Entorno de ejecución (para el informe)
# ---------------------------------------------------------------
def info_entorno():
    """Imprime SO, versiones y parámetros de float32 / float64."""
    print("SO:", platform.system(), platform.release(), platform.machine())
    print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
    for dt in (np.float32, np.float64):
        f = np.finfo(dt)
        print(f"{dt.__name__}: {f.bits} bits | eps = {f.eps:.3e} "
              f"| dígitos decimales ~ {f.precision}")


# ---------------------------------------------------------------
# Autoprueba rápida: python utilidades.py
# ---------------------------------------------------------------
if __name__ == "__main__":
    info_entorno()
    eps = generar_micro_transacciones(1000)
    print("\nN =", eps.size, "| dtype:", eps.dtype,
          "| min/max:", eps.min(), eps.max())
    assert eps.size == 1000 and 1e-3 <= eps.min() and eps.max() <= 1e-2

    assert error_abs(10.0, 12.5) == 2.5
    assert monto_perdido(10.0, 12.5) == -2.5
    assert math.isclose(error_rel(99.0, 100.0), 0.01)
    assert digitos_significativos(0.0, np.float32) == 6.0
    assert math.isclose(digitos_significativos(1e-3), 3.0)
    assert digitos_significativos(5.0) == 0.0          # error > 100 %
    assert castear(eps, np.float32).dtype == np.float32
    r = resumen_error(np.float32(99.0), 100.0, np.float32)
    assert math.isclose(r["error_rel"], 0.01) and r["monto_perdido"] == -1.0
    encabezado("Ejemplo de formato")
    imprimir_resultado("demo", r)
    imprimir_tabla([[1000, 1e-3, 2e-3], [10000, 5e-3, 1e-3]], ["N", "A", "B"])
    print("\nTodas las pruebas de utilidades pasaron.")
