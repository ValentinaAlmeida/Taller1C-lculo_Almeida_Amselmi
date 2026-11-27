"""
modulo3_cancelacion.py  (Parte 3 del taller)
Cancelación en balances diferenciales: ΔV = Vfinal - V0.
Vía A (inestable) vs Vía B (estable), más un diagnóstico intermedio.
"""
import math
import numpy as np

from modulo1_absorcion import suma_ingenua
from modulo2_kahan import suma_kahan
from utilidades import castear, resumen_error, error_rel, digitos_significativos


# ---------------------------------------------------------------
# 1. La cuenta
# ---------------------------------------------------------------
def crear_cuenta(epsilons, V0=1e12, dtype=np.float64):
    """
    Modela la cuenta: saldo inicial V0 y los incrementos ya casteados a 'dtype'.
    Guarda las referencias exactas (fsum): ΔV_ref depende solo de las ε,
    Vfinal_ref = V0 + ΔV_ref calculado sin redondeos intermedios.
    """
    eps = castear(epsilons, dtype)
    V0 = dtype(V0)
    return {
        "V0": V0,
        "eps": eps,
        "dtype": dtype,
        "dV_ref": math.fsum(eps.tolist()),
        "Vfinal_ref": math.fsum([float(V0)] + eps.tolist()),
    }


# ---------------------------------------------------------------
# 2. Las estrategias
# ---------------------------------------------------------------
def via_A(cuenta):
    """Inestable: Vfinal sumando secuencialmente desde V0, y luego Vfinal - V0."""
    dt = cuenta["dtype"]
    Vfinal = suma_ingenua(cuenta["V0"], cuenta["eps"], dt)
    return {"Vfinal": Vfinal, "dV": dt(Vfinal - cuenta["V0"])}


def via_B(cuenta):
    """
    Estable: se acumulan primero los incrementos solos, de forma compensada
    (Kahan, partiendo de 0), y solo después se asocian al saldo base.
    ΔV sale directo de la suma: nunca se resta Vfinal - V0.
    """
    dt = cuenta["dtype"]
    dV = suma_kahan(0.0, cuenta["eps"], dt)
    return {"Vfinal": dt(cuenta["V0"] + dV), "dV": dV}


def via_kahan_con_resta(cuenta):
    """
    DIAGNÓSTICO: Kahan sobre la base grande y luego se resta (Vía A con Kahan).
    Muestra el límite que queda aunque la suma sea buena: Vfinal ya es un
    número de magnitud 1e12 redondeado, y al restar V0 esos redondeos quedan
    como error relativo grande frente a ΔV.
    """
    dt = cuenta["dtype"]
    Vfinal = suma_kahan(cuenta["V0"], cuenta["eps"], dt)
    return {"Vfinal": Vfinal, "dV": dt(Vfinal - cuenta["V0"])}


# ---------------------------------------------------------------
# 3. Comparación y análisis de dígitos
# ---------------------------------------------------------------
def comparar_vias(cuenta):
    """Resumen de errores de ΔV (contra dV_ref) para cada vía."""
    dt = cuenta["dtype"]
    vias = {
        "Vía A (ingenua + resta)": via_A,
        "Kahan + resta (diagnóstico)": via_kahan_con_resta,
        "Vía B (incrementos compensados)": via_B,
    }
    out = {}
    for nombre, f in vias.items():
        r = f(cuenta)
        res = resumen_error(r["dV"], cuenta["dV_ref"], dt)
        res["Vfinal"] = float(r["Vfinal"])
        out[nombre] = res
    return out


def analisis_digitos(cuenta):
    """
    Cuantifica qué pasa con los dígitos en la Vía A:
    dígitos correctos de Vfinal vs dígitos correctos de ΔV = Vfinal - V0.
    """
    dt = cuenta["dtype"]
    r = via_A(cuenta)
    dig_V = digitos_significativos(error_rel(r["Vfinal"], cuenta["Vfinal_ref"]), dt)
    dig_dV = digitos_significativos(error_rel(r["dV"], cuenta["dV_ref"]), dt)
    return {
        "dig_Vfinal": dig_V,
        "dig_dV": dig_dV,
        "perdidos": dig_V - dig_dV,
        "log10(Vfinal/dV)": math.log10(cuenta["Vfinal_ref"] / cuenta["dV_ref"]),
    }


def barrido_V0(epsilons, valores_V0=(1e12, 1e13, 1e14), dtype=np.float64):
    """Error relativo de ΔV en cada vía para varios saldos base."""
    filas = []
    for V0 in valores_V0:
        c = crear_cuenta(epsilons, V0, dtype)
        r = comparar_vias(c)
        filas.append([float(V0)] + [v["error_rel"] for v in r.values()])
    columnas = ["V0"] + list(r.keys())
    return columnas, filas


# ---------------------------------------------------------------
# Autoprueba: python modulo3_cancelacion.py
# ---------------------------------------------------------------
if __name__ == "__main__":
    from utilidades import generar_micro_transacciones
    eps = generar_micro_transacciones(100_000)
    c = crear_cuenta(eps, 1e12)
    rA, rB = via_A(c), via_B(c)
    assert rA["dV"].dtype == np.float64 and rB["dV"].dtype == np.float64
    # ΔV de la vía B coincide con fsum de las ε (estable)
    assert error_rel(rB["dV"], c["dV_ref"]) < 1e-14
    # y es estrictamente mejor que la vía A
    assert error_rel(rB["dV"], c["dV_ref"]) < error_rel(rA["dV"], c["dV_ref"])
    print("Pruebas del módulo 3 pasaron.")
