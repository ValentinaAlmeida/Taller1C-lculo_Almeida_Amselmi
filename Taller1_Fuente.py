# Taller 1: El Ataque de los Centavos Fantasmas — código fuente consolidado
import math
import platform
import sys
import numpy as np
import itertools
from decimal import Decimal, getcontext
import time
import matplotlib.pyplot as plt
import argparse


# ====================================================================
# MÓDULO: utilidades
# ====================================================================
# utilidades.py
# Funciones compartidas por todos los módulos del Taller 1:
# datos de entrada, métricas de error y reporte del entorno.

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


# ====================================================================
# MÓDULO: modulo1_absorcion
# ====================================================================
# modulo1_absorcion.py  (Parte 1 del taller)
# Suma ingenua (la que acumula error a propósito) y valores de referencia.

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


# ====================================================================
# MÓDULO: modulo2_kahan
# ====================================================================
# modulo2_kahan.py  (Parte 2 del taller)
# Suma compensada de Kahan, comparación con np.sum() y barrido del error vs N.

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


# ====================================================================
# MÓDULO: modulo3_cancelacion
# ====================================================================
# modulo3_cancelacion.py  (Parte 3 del taller)
# Cancelación en balances diferenciales: ΔV = Vfinal - V0.
# Vía A (inestable) vs Vía B (estable), más un diagnóstico intermedio.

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


# ====================================================================
# MÓDULO: graficas
# ====================================================================
# graficas.py
# Gráfica log-log del error absoluto vs N para los distintos métodos.

# Cada método: color, marcador y estilo de línea distintos
# (se distinguen también si se imprime en blanco y negro)
ESTILOS = {
    "Ingenua": dict(color="tab:red",   marker="o", linestyle="-"),
    "np.sum":  dict(color="tab:blue",  marker="s", linestyle="--"),
    "Kahan":   dict(color="tab:green", marker="^", linestyle=":"),
}
PISO = 1e-20   # un error exactamente 0 no se puede dibujar en escala log


def graficar_en_eje(ax, barrido, titulo):
    """Dibuja las curvas de un barrido en un eje de matplotlib."""
    N = barrido["N"]
    hubo_ceros = False
    for metodo, estilo in ESTILOS.items():
        errores = barrido[metodo]
        tiene_cero = any(e == 0 for e in errores)
        hubo_ceros = hubo_ceros or tiene_cero
        y = [max(e, PISO) for e in errores]           # 0 -> piso
        etiqueta = metodo + (" (0 dibujado en el piso)" if tiene_cero else "")
        ax.loglog(N, y, label=etiqueta, linewidth=1.8, markersize=6, **estilo)
    ax.set_xlabel("N (número de transacciones)")
    ax.set_ylabel("Error absoluto")
    ax.set_title(titulo)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    return hubo_ceros


def graficar_barridos(barridos, archivo=None, mostrar=True):
    """
    'barridos' = {"título del experimento": resultado de barrido_errores, ...}
    Una figura con un subgráfico por experimento.
    """
    n = len(barridos)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5), squeeze=False)
    for ax, (titulo, barrido) in zip(axes[0], barridos.items()):
        graficar_en_eje(ax, barrido, titulo)
    fig.tight_layout()
    if archivo:
        fig.savefig(archivo, dpi=200)     # antes de show()
    if mostrar:
        plt.show()
    return fig


# ====================================================================
# MÓDULO: main
# ====================================================================
# main.py — Taller 1: El Ataque de los Centavos Fantasmas
# Orquesta las Partes 1, 2 y 3.
# Uso:
#     python main.py                 # N = 10^7 (tarda unos 2 minutos)
#     python main.py --N 100000      # prueba rápida
#     python main.py --no-mostrar    # guarda la gráfica sin abrir la ventana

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
