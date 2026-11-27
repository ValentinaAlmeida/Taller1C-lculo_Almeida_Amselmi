"""
auditoria_ia.py  (apoyo para la Parte 4)
Banco de pruebas para las estrategias que suele sugerir una IA al sumar
micro-transacciones sobre un saldo grande y calcular ΔV = Vfinal - V0.

Medición: el error absoluto de Vfinal y el de ΔV = Vfinal - V0 son el MISMO
número (Vfinal_calc - Vfinal_real = ΔV_calc - ΔV_real). Cambia el error
RELATIVO: se divide entre Vfinal (pequeño) o entre ΔV (mucho menor).
La diferencia se calcula en np.longdouble para no añadir redondeos propios.
"""
import math
import sys
import numpy as np

from modulo1_absorcion import suma_ingenua
from modulo2_kahan import suma_kahan, suma_np
from utilidades import castear, generar_micro_transacciones, encabezado, imprimir_tabla


def estrategias(S0, eps, dtype):
    """Cada entrada devuelve el Vfinal que calcularía esa estrategia."""
    asc = np.sort(eps)               # eps ya viene casteado a dtype
    desc = asc[::-1].copy()
    est = {
        "Original, desde S0": lambda: suma_ingenua(S0, eps, dtype),
        "Ascendente, desde S0": lambda: suma_ingenua(S0, asc, dtype),
        "Descendente, desde S0": lambda: suma_ingenua(S0, desc, dtype),
        "Ascendente: eps solas, luego +S0":
            lambda: dtype(dtype(S0) + suma_ingenua(0.0, asc, dtype)),
        "np.sum(eps) + S0": lambda: suma_np(S0, eps, dtype, incluir_S0=False),
        "Kahan desde S0": lambda: suma_kahan(S0, eps, dtype),
    }
    if dtype is np.float64:          # sum() nativo solo tiene sentido en float64
        est["sum() de Python"] = lambda: sum([float(S0)] + eps.tolist())
    # Precisión extendida: depende de la plataforma (ver np.finfo(np.longdouble))
    ld = np.longdouble
    est["longdouble ingenua"] = lambda: suma_ingenua(S0, eps, ld)
    return est


def auditar(S0, epsilons, dtype=np.float64):
    eps = castear(epsilons, dtype)
    dV_ref = math.fsum(eps.tolist())             # ΔV real (exacto, redondeado)
    V_ref = float(S0) + dV_ref
    filas = []
    for nombre, f in estrategias(S0, eps, dtype).items():
        Vf = f()
        dV = np.longdouble(Vf) - np.longdouble(S0)   # resta sin error añadido
        e_abs = abs(float(dV - np.longdouble(dV_ref)))
        filas.append([nombre, f"{e_abs:.3e}", f"{e_abs / V_ref:.3e}", f"{e_abs / dV_ref:.3e}"])
    return filas


if __name__ == "__main__":
    ld = np.finfo(np.longdouble)
    print(f"longdouble en esta plataforma: {ld.bits} bits, eps = {ld.eps:.3e}")
    print("(en Windows y en Macs con Apple Silicon longdouble = float64: sin ganancia)")
    print("Python", sys.version.split()[0], "(sum() compensado a partir de 3.12)")
    eps = generar_micro_transacciones()
    cols = ["Estrategia", "Error abs.", "Err. rel. Vfinal", "Err. rel. ΔV"]
    for dt, S0 in ((np.float64, 1e12), (np.float64, 1e14), (np.float32, 1e6)):
        encabezado(f"{dt.__name__}, S0 = {S0:.0e}, N = {len(eps)}")
        imprimir_tabla(auditar(S0, eps, dt), cols, 34)
