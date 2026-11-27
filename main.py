"""
main.py — Taller 1: El Ataque de los Centavos Fantasmas
Orquesta las Partes 1, 2 y 3.

Uso:
    python main.py                 # N = 10^7 (tarda unos 2 minutos)
    python main.py --N 100000      # prueba rápida
    python main.py --no-mostrar    # guarda la gráfica sin abrir la ventana
"""
import argparse
import numpy as np

from utilidades import generar_micro_transacciones, info_entorno, resumen_error
from utilidades import encabezado, imprimir_resultado, imprimir_tabla
from modulo1_absorcion import suma_ingenua, suma_referencia, suma_referencia_decimal
from modulo2_kahan import comparar_metodos, barrido_errores
from modulo3_cancelacion import crear_cuenta, comparar_vias, analisis_digitos, barrido_V0
from graficas import graficar_barridos

# (tipo, saldo base) de cada experimento, según el enunciado
EXPERIMENTOS = ((np.float64, 1e12), (np.float32, 1e6))


def etiqueta(dtype, S0):
    return f"{dtype.__name__}, S0 = {S0:.0e}"


# ---------------------------------------------------------------
# PARTE 1: absorción en sumas masivas
# ---------------------------------------------------------------
def parte1(eps):
    encabezado("PARTE 1: Absorción en sumas masivas (suma ingenua vs referencia)")
    filas = []
    for dt, S0 in EXPERIMENTOS:
        calc = suma_ingenua(S0, eps, dt)
        ref = suma_referencia(S0, eps, dt)
        r = resumen_error(calc, ref, dt)
        imprimir_resultado(etiqueta(dt, S0), r)
        filas.append([etiqueta(dt, S0), f"{r['valor']:.4f}", f"{r['referencia']:.4f}",
                      f"{r['monto_perdido']:+.3e}", f"{r['error_rel']:.3e}",
                      f"{r['digitos']:.1f}"])

    print("\nResumen comparativo:")
    imprimir_tabla(filas, ["Experimento", "Obtenido", "Referencia", "Monto perdido",
                           "Error rel.", "Dígitos"], ancho=22)

    # Validación de la referencia con aritmética decimal (sobre un tramo: es lenta)
    eps_v = eps[:100_000]
    print("\nValidación fsum vs Decimal (primeras 100000 transacciones):")
    for dt, S0 in EXPERIMENTOS:
        d = abs(float(suma_referencia_decimal(S0, eps_v, dt)) - suma_referencia(S0, eps_v, dt))
        print(f"  {etiqueta(dt, S0)}: |fsum - decimal| = {d:.3e}")


# ---------------------------------------------------------------
# PARTE 2: Kahan, np.sum y barrido de N
# ---------------------------------------------------------------
def parte2(eps, archivo, mostrar):
    encabezado("PARTE 2: Suma de Kahan vs ingenua vs np.sum")
    barridos = {}
    for dt, S0 in EXPERIMENTOS:
        res = comparar_metodos(S0, eps, dt)
        print(f"\n{etiqueta(dt, S0)}, N = {len(eps)}")
        filas = [[nombre, f"{r['error_abs']:.3e}", f"{r['error_rel']:.3e}",
                  f"{r['digitos']:.1f}", f"{r['tiempo']:.2f} s"]
                 for nombre, r in res.items()]
        imprimir_tabla(filas, ["Método", "Error abs.", "Error rel.", "Dígitos", "Tiempo"], 20)
        barridos[etiqueta(dt, S0)] = barrido_errores(S0, eps, dt)

    print("\nNota: en Kahan, c = (t - suma) - y es una resta de números casi iguales,")
    print("pero es cancelación BENIGNA: t y suma son floats exactos, la resta es exacta")
    print("(lema de Sterbenz) y lo que queda es justo el error de redondeo del paso.")
    print("Error 0 = coincide con la referencia redondeada a float64, no precisión infinita.")

    graficar_barridos(barridos, archivo=archivo, mostrar=mostrar)
    print(f"Gráfica guardada en: {archivo}")


# ---------------------------------------------------------------
# PARTE 3: cancelación en balances diferenciales
# ---------------------------------------------------------------
def parte3(eps):
    encabezado("PARTE 3: Cancelación en balances (ΔV = Vfinal - V0)")
    c = crear_cuenta(eps, 1e12, np.float64)
    print(f"V0 = 1e12 | ΔV de referencia = {c['dV_ref']:.6f}")
    res = comparar_vias(c)
    filas = [[nombre, f"{r['valor']:.6f}", f"{r['error_abs']:.3e}",
              f"{r['error_rel']:.3e}", f"{r['digitos']:.1f}"] for nombre, r in res.items()]
    imprimir_tabla(filas, ["Vía", "ΔV obtenido", "Error abs.", "Error rel.", "Dígitos"], 32)

    a = analisis_digitos(c)
    print(f"\nVía A: dígitos correctos de Vfinal = {a['dig_Vfinal']:.2f}, "
          f"de ΔV = {a['dig_dV']:.2f}")
    print(f"       dígitos perdidos en la resta = {a['perdidos']:.2f}  "
          f"(teoría: log10(Vfinal/ΔV) = {a['log10(Vfinal/dV)']:.2f})")

    print("\nEfecto del saldo base V0 (error relativo de ΔV):")
    _, filas = barrido_V0(eps)
    imprimir_tabla(filas, ["V0", "Vía A", "Kahan + resta", "Vía B"], 16)

    print("\nNota: la resta Vfinal - V0 es exacta (Sterbenz); el daño ya estaba hecho")
    print("en Vfinal. Eso es cancelación CATASTRÓFICA: los dígitos principales coinciden")
    print("y se anulan, y el error absoluto heredado queda enorme frente a ΔV (pequeño).")
    print("Amplificación ≈ |Vfinal| / |ΔV|. Incluso Kahan + resta tiene un piso (ulp de")
    print("Vfinal); la Vía B evita el problema al no formar el número grande.")


def main():
    ap = argparse.ArgumentParser(description="Taller 1: El Ataque de los Centavos Fantasmas")
    ap.add_argument("--N", type=int, default=10**7, help="número de micro-transacciones")
    ap.add_argument("--no-mostrar", action="store_true", help="no abrir la ventana de la gráfica")
    ap.add_argument("--salida", default="error_vs_N.png", help="archivo de la gráfica")
    args = ap.parse_args()

    encabezado("ENTORNO")
    info_entorno()
    eps = generar_micro_transacciones(args.N)       # semilla 2026
    print(f"\nN = {args.N} micro-transacciones en [1e-3, 1e-2], semilla 2026")

    parte1(eps)
    parte2(eps, args.salida, mostrar=not args.no_mostrar)
    parte3(eps)


if __name__ == "__main__":
    main()
