# Taller 1: El Ataque de los Centavos Fantasmas — código fuente consolidado
#
# Uso:
#     python Taller1_Fuente.py                       # N = 10^7 (varios minutos)
#     python Taller1_Fuente.py --N 100000            # prueba rápida
#     python Taller1_Fuente.py --no-mostrar          # guarda la gráfica sin abrir ventana
#     python Taller1_Fuente.py --N-orden 1000000     # tamaño usado en la prueba de orden
#
# Todos los experimentos parten de np.random.seed(2026) y de los mismos ε.
import argparse
import itertools
import math
import platform
import sys
import time
from decimal import Decimal, localcontext

import matplotlib.pyplot as plt
import numpy as np


# ====================================================================
# MÓDULO: utilidades
# Datos de entrada, métricas de error y reporte del entorno.
# ====================================================================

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


def ulp_de(x, dtype=np.float64):
    """Espaciado entre flotantes consecutivos (ulp) alrededor de x, en 'dtype'."""
    return float(np.spacing(dtype(x)))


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
    los números float se muestran en notación científica.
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


# ====================================================================
# MÓDULO: modulo1_absorcion  (Parte 1 del taller)
# Suma ingenua (la que acumula error a propósito) y valores de referencia.
# ====================================================================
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


def suma_referencia_decimal(S0, epsilons, dtype=np.float64, precision=100):
    """
    Segunda referencia, independiente de fsum, con aritmética decimal.
    Decimal(float) representa el float EXACTO. Un float64 cercano a 1e-3 tiene
    ~62 decimales y S0 = 1e12 aporta 13 dígitos enteros (~75 dígitos en total),
    por eso se usan 100 dígitos: la suma resulta exacta.
    Usa un contexto LOCAL (no modifica la precisión global de Decimal).
    Más lenta que fsum: sirve para validar, no para el barrido completo.
    """
    eps = castear(epsilons, dtype)
    with localcontext() as ctx:
        ctx.prec = precision
        total = Decimal(float(dtype(S0)))
        for e in eps.tolist():
            total += Decimal(e)
    return total


def regimen_absorcion(S0, epsilons, dtype=np.float64):
    """
    Diagnóstico teórico (ecuación (2) del enunciado) al nivel de S0:
    ulp(S0), ulp/2 y fracción de ε que se absorbe por completo (ε < ulp/2,
    pues se redondea de vuelta a S0 y el incremento desaparece).
    """
    eps = castear(epsilons, dtype)
    ulp = ulp_de(S0, dtype)
    mitad = ulp / 2.0
    return {
        "ulp": ulp,
        "mitad_ulp": mitad,
        "eps_max": float(eps.max()),
        "frac_absorbidos": float(np.mean(eps.astype(np.float64) < mitad)),
    }


# ====================================================================
# MÓDULO: modulo2_kahan  (Parte 2 del taller)
# Kahan, Neumaier, suma por pares, np.sum() y barrido del error vs N.
# ====================================================================

# ---------------------------------------------------------------
# 1. Sumas compensadas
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


def suma_neumaier(S0, epsilons, dtype=np.float64):
    """
    Suma compensada de Neumaier (Kahan-Babuška). A diferencia de Kahan, es
    robusta cuando el sumando es mayor que la suma parcial: el residuo se
    calcula según cuál de los dos tenga mayor magnitud, y la compensación
    se aplica una sola vez al final.
    """
    eps = castear(epsilons, dtype)
    suma = dtype(S0)
    c = dtype(0)
    for e in eps:
        t = dtype(suma + e)
        if abs(suma) >= abs(e):
            c = dtype(c + dtype(dtype(suma - t) + e))   # dígitos perdidos de e
        else:
            c = dtype(c + dtype(dtype(e - t) + suma))   # dígitos perdidos de suma
        suma = t
    return dtype(suma + c)


# ---------------------------------------------------------------
# 2. Suma por pares (propia) y np.sum() en sus dos variantes
# ---------------------------------------------------------------
def _arbol_pares(arr):
    """Reduce 'arr' sumando vecinos nivel a nivel (árbol binario, ~log2 N niveles)."""
    while arr.size > 1:
        if arr.size % 2:                       # si es impar, la cola pasa tal cual al nivel siguiente
            cola = arr[-1:]
            arr = np.concatenate((arr[:-1:2] + arr[1:-1:2], cola))
        else:
            arr = arr[0::2] + arr[1::2]
    return arr[0]


def suma_pares(S0, epsilons, dtype=np.float64):
    """
    Suma por pares (divide y vencerás) implementada con NumPy vectorizado, en 'dtype'.
    Cota de error O(log2(N)·u) frente a O(N·u) de la suma secuencial.
    S0 se asocia al final (acumulación separada de los incrementos).
    """
    eps = castear(epsilons, dtype)
    if eps.size == 0:
        return dtype(S0)
    return dtype(dtype(S0) + dtype(_arbol_pares(eps)))


def suma_np(S0, epsilons, dtype=np.float64, incluir_S0=True):
    """
    np.sum usa suma por pares (pairwise). Hay dos formas de usarla:
    - incluir_S0=True : np.sum sobre el arreglo [S0, ε1, ..., εN]
    - incluir_S0=False: dtype(S0) + np.sum(ε)  (acumulación separada)
    """
    eps = castear(epsilons, dtype)
    if incluir_S0:
        return np.sum(np.concatenate((np.array([S0], dtype=dtype), eps)), dtype=dtype)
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
        "Neumaier": lambda: suma_neumaier(S0, epsilons, dtype),
        "np.sum (con S0)": lambda: suma_np(S0, epsilons, dtype, True),
        "S0 + np.sum(eps)": lambda: suma_np(S0, epsilons, dtype, False),
        "Pares (propia)": lambda: suma_pares(S0, epsilons, dtype),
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
    N_min = min(N_min, N_max)
    pts = np.logspace(np.log10(N_min), np.log10(N_max), cantidad)
    enteros = {int(round(p)) for p in pts[:-1]}
    enteros.add(int(N_max))                 # el último punto es exactamente N_max
    return sorted(enteros)


def _trayectoria(S0, eps, dtype, puntos, metodo):
    """
    Recorre eps UNA vez y guarda la suma parcial en cada punto de control.
    metodo: 'ingenua' | 'kahan' | 'neumaier'.
    """
    suma = dtype(S0)
    c = dtype(0)
    parciales = {}
    previo = 0
    for n in puntos:
        if metodo == "ingenua":
            for e in eps[previo:n]:
                suma = dtype(suma + e)
        elif metodo == "kahan":
            for e in eps[previo:n]:
                y = dtype(e - c)
                t = dtype(suma + y)
                c = dtype(dtype(t - suma) - y)
                suma = t
        else:  # neumaier
            for e in eps[previo:n]:
                t = dtype(suma + e)
                if abs(suma) >= abs(e):
                    c = dtype(c + dtype(dtype(suma - t) + e))
                else:
                    c = dtype(c + dtype(dtype(e - t) + suma))
                suma = t
        # Neumaier: el valor parcial es suma + c (sin alterar el estado del bucle)
        parciales[n] = dtype(suma + c) if metodo == "neumaier" else suma
        previo = n
    return parciales


def barrido_errores(S0, epsilons, dtype=np.float64, puntos=None, completos=None):
    """
    Error absoluto de cada método en cada N de 'puntos'.
    Ingenua, Kahan y Neumaier: una sola pasada. np.sum, pares y fsum: se recalculan
    por prefijo (son vectorizados/rápidos).
    'completos' (opcional): resultado de comparar_metodos() con todas las ε. Si se
    entrega, el último punto (N = len(eps)) se reutiliza y no se vuelve a recorrer.
    Devuelve {"N": [...], "Ingenua": [...], "Kahan": [...], "Neumaier": [...],
              "np.sum": [...], "Pares (propia)": [...]}.
    """
    eps = castear(epsilons, dtype)
    N = len(eps)
    puntos = puntos or puntos_de_control(N)
    pts_trayectoria = [p for p in puntos if p < N] if completos is not None else list(puntos)

    tray = {m: _trayectoria(S0, eps, dtype, pts_trayectoria, m)
            for m in ("ingenua", "kahan", "neumaier")}
    out = {"N": list(puntos), "Ingenua": [], "Kahan": [], "Neumaier": [],
           "np.sum": [], "Pares (propia)": []}

    for n in puntos:
        if completos is not None and n == N:
            out["Ingenua"].append(completos["Ingenua"]["error_abs"])
            out["Kahan"].append(completos["Kahan"]["error_abs"])
            out["Neumaier"].append(completos["Neumaier"]["error_abs"])
            out["np.sum"].append(completos["np.sum (con S0)"]["error_abs"])
            out["Pares (propia)"].append(completos["Pares (propia)"]["error_abs"])
            continue
        ref = suma_referencia(S0, eps[:n], dtype)
        out["Ingenua"].append(error_abs(tray["ingenua"][n], ref))
        out["Kahan"].append(error_abs(tray["kahan"][n], ref))
        out["Neumaier"].append(error_abs(tray["neumaier"][n], ref))
        out["np.sum"].append(error_abs(suma_np(S0, eps[:n], dtype, True), ref))
        out["Pares (propia)"].append(error_abs(suma_pares(S0, eps[:n], dtype), ref))
    return out


# ====================================================================
# MÓDULO: modulo3_cancelacion  (Parte 3 del taller)
# Cancelación en balances diferenciales: ΔV = Vfinal - V0.
# Vía A (inestable) vs Vía B (estable), más un diagnóstico intermedio.
# ====================================================================

# ---------------------------------------------------------------
# 1. La cuenta
# ---------------------------------------------------------------
def crear_cuenta(epsilons, V0=1e12, dtype=np.float64, base=None):
    """
    Modela la cuenta: saldo inicial V0 y los incrementos ya casteados a 'dtype'.
    Guarda las referencias exactas (fsum): ΔV_ref depende solo de las ε,
    Vfinal_ref = V0 + ΔV_ref calculado sin redondeos intermedios.

    'base' (opcional): otra cuenta con las MISMAS ε y dtype. Se reutilizan sus ε,
    su ΔV_ref y el caché de la Vía B (que no depende de V0), evitando recalcular
    una suma de 10^7 términos por cada saldo base del barrido.
    """
    V0 = dtype(V0)
    if base is not None:
        eps, dV_ref, cache_dV = base["eps"], base["dV_ref"], base["_cache_dV"]
    else:
        eps = castear(epsilons, dtype)
        dV_ref, cache_dV = math.fsum(eps.tolist()), {}
    return {
        "V0": V0,
        "eps": eps,
        "dtype": dtype,
        "dV_ref": dV_ref,
        "Vfinal_ref": math.fsum([float(V0)] + eps.tolist()),
        "_cache": {},         # resultados de cada vía (dependen de V0)
        "_cache_dV": cache_dV,  # ΔV compensado desde 0 (NO depende de V0)
    }


def _dV_compensado(cuenta, metodo):
    """ΔV acumulado de forma compensada desde 0 (se calcula una sola vez por conjunto de ε)."""
    cache = cuenta["_cache_dV"]
    if metodo not in cache:
        f = suma_kahan if metodo == "kahan" else suma_neumaier
        cache[metodo] = f(0.0, cuenta["eps"], cuenta["dtype"])
    return cache[metodo]


# ---------------------------------------------------------------
# 2. Las estrategias
# ---------------------------------------------------------------
def via_A(cuenta):
    """Inestable: Vfinal sumando secuencialmente desde V0, y luego Vfinal - V0."""
    dt = cuenta["dtype"]
    Vfinal = suma_ingenua(cuenta["V0"], cuenta["eps"], dt)
    return {"Vfinal": Vfinal, "dV": dt(Vfinal - cuenta["V0"])}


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


def via_B(cuenta):
    """
    Estable: se acumulan primero los incrementos solos, de forma compensada
    (Kahan, partiendo de 0), y solo después se asocian al saldo base.
    ΔV sale directo de la suma: nunca se resta Vfinal - V0.
    """
    dt = cuenta["dtype"]
    dV = _dV_compensado(cuenta, "kahan")
    return {"Vfinal": dt(cuenta["V0"] + dV), "dV": dV}


def via_B_neumaier(cuenta):
    """Variante de la Vía B con Neumaier (más robusta si algún ε supera a la suma parcial)."""
    dt = cuenta["dtype"]
    dV = _dV_compensado(cuenta, "neumaier")
    return {"Vfinal": dt(cuenta["V0"] + dV), "dV": dV}


# (nombre largo, nombre corto para tablas, función)
VIAS = (
    ("Vía A (ingenua + resta)", "Vía A", via_A),
    ("Kahan + resta (diagnóstico)", "Kahan+resta", via_kahan_con_resta),
    ("Vía B (Kahan, incrementos aparte)", "Vía B (K)", via_B),
    ("Vía B' (Neumaier, incrementos aparte)", "Vía B (N)", via_B_neumaier),
)


# ---------------------------------------------------------------
# 3. Comparación y análisis de dígitos
# ---------------------------------------------------------------
def _correr(cuenta, via):
    """Ejecuta una vía una sola vez por cuenta (memoización)."""
    clave = via.__name__
    if clave not in cuenta["_cache"]:
        cuenta["_cache"][clave] = via(cuenta)
    return cuenta["_cache"][clave]


def comparar_vias(cuenta):
    """Resumen de errores de ΔV (contra dV_ref) para cada vía."""
    dt = cuenta["dtype"]
    out = {}
    for nombre, _, f in VIAS:
        r = _correr(cuenta, f)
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
    r = _correr(cuenta, via_A)
    dig_V = digitos_significativos(error_rel(r["Vfinal"], cuenta["Vfinal_ref"]), dt)
    dig_dV = digitos_significativos(error_rel(r["dV"], cuenta["dV_ref"]), dt)
    return {
        "dig_Vfinal": dig_V,
        "dig_dV": dig_dV,
        "perdidos": dig_V - dig_dV,
        "log10(Vfinal/dV)": math.log10(cuenta["Vfinal_ref"] / cuenta["dV_ref"]),
    }


def barrido_V0(epsilons, valores_V0=(1e12, 1e13, 1e14), dtype=np.float64,
               cuentas_previas=None):
    """Error relativo de ΔV en cada vía para varios saldos base."""
    cuentas_previas = cuentas_previas or {}
    base = next(iter(cuentas_previas.values()), None)
    filas = []
    for V0 in valores_V0:
        c = cuentas_previas.get(V0) or crear_cuenta(epsilons, V0, dtype, base=base)
        base = base or c
        r = comparar_vias(c)
        filas.append([float(V0)] + [v["error_rel"] for v in r.values()])
    columnas = ["V0"] + [corto for _, corto, _ in VIAS]
    return columnas, filas


# ---------------------------------------------------------------
# 4. Sensibilidad al orden de los datos (apoyo a la Parte 4)
# ---------------------------------------------------------------
def sensibilidad_orden(epsilons, S0, dtype, n):
    """
    Evalúa si reordenar los ε (original / ascendente / descendente) mejora la
    suma o la variación neta. Usa los primeros n datos para que sea rápido.
    """
    base = castear(epsilons[:n], dtype)
    ordenes = {
        "original": base,
        "ascendente": np.sort(base),
        "descendente": np.sort(base)[::-1],
    }
    filas = []
    for nombre, arr in ordenes.items():
        arr = np.ascontiguousarray(arr)
        c = crear_cuenta(arr, S0, dtype)
        rA = _correr(c, via_A)
        rB = _correr(c, via_B)
        e_np = error_abs(suma_np(S0, arr, dtype, True), c["Vfinal_ref"])
        filas.append([
            nombre,
            error_abs(rA["Vfinal"], c["Vfinal_ref"]),   # E_abs suma ingenua
            e_np,                                        # E_abs np.sum
            error_rel(rA["dV"], c["dV_ref"]),            # E_rel ΔV Vía A
            error_rel(rB["dV"], c["dV_ref"]),            # E_rel ΔV Vía B
        ])
    return filas


# ====================================================================
# MÓDULO: graficas
# Gráfica log-log del error absoluto vs N para los distintos métodos.
# ====================================================================

# Cada método: color, marcador y estilo de línea distintos
# (se distinguen también si se imprime en blanco y negro)
ESTILOS = {
    "Ingenua":        dict(color="#9B5DE5", marker="o", linestyle="-"),
    "np.sum":         dict(color="#FF70A6", marker="s", linestyle="--"),
    "Kahan":          dict(color="#6EC6FF", marker="^", linestyle=":"),
    "Neumaier":       dict(color="#F5B700", marker="d", linestyle="-."),
    "Pares (propia)": dict(color="#2EC4B6", marker="v", linestyle=(0, (5, 2))),
}


def graficar_en_eje(ax, barrido, titulo):
    """
    Dibuja las curvas de un barrido en un eje de matplotlib.
    - Un error exactamente 0 no se puede dibujar en escala log: se dibuja en un
      "piso" UNA década por debajo del menor error positivo (no 20-30 décadas),
      para no aplastar los datos reales, y se avisa en la leyenda.
    - Se añaden rectas de referencia ∝ N y ∝ √N ancladas a la curva ingenua.
    """
    N = barrido["N"]
    positivos = [e for m in ESTILOS for e in barrido[m] if e > 0]
    piso = min(positivos) / 10.0 if positivos else 1e-20

    hubo_ceros = False
    for metodo, estilo in ESTILOS.items():
        errores = barrido[metodo]
        tiene_cero = any(e == 0 for e in errores)
        hubo_ceros = hubo_ceros or tiene_cero
        y = [e if e > 0 else piso for e in errores]
        etiqueta = metodo + (" (con ceros en el piso)" if tiene_cero else "")
        ax.loglog(N, y, label=etiqueta, linewidth=1.8, markersize=6, **estilo)

    ing = barrido["Ingenua"]
    k0 = next((i for i, e in enumerate(ing) if e > 0), None)
    if k0 is not None and len(N) - k0 >= 2:
        N0, E0 = N[k0], ing[k0]
        Ns = np.array(N[k0:], dtype=float)
        ax.loglog(Ns, E0 * (Ns / N0), color="gray", linestyle=(0, (1, 3)),
                  linewidth=1.2, label="∝ N (referencia)")
        ax.loglog(Ns, E0 * np.sqrt(Ns / N0), color="gray", linestyle=(0, (4, 3)),
                  linewidth=1.2, label="∝ √N (referencia)")

    if hubo_ceros:
        ax.axhline(piso, color="gray", linewidth=0.8, alpha=0.6)
        ax.text(N[0], piso * 1.4, "error = 0 (dibujado en esta línea)",
                fontsize=7, color="gray")

    ax.set_xlabel("N (número de transacciones)")
    ax.set_ylabel("Error absoluto")
    ax.set_title(titulo)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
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
    fig.suptitle("Evolución del error absoluto vs. N (escala log-log)")
    fig.tight_layout()
    if archivo:
        fig.savefig(archivo, dpi=200)     # antes de show()
    if mostrar:
        plt.show()
    else:
        plt.close(fig)
    return fig


# ====================================================================
# MÓDULO: main
# Orquesta las Partes 1, 2, 3 y la prueba de orden (apoyo a la Parte 4).
# ====================================================================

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

        # Diagnóstico teórico: ulp(S0) frente al tamaño de los incrementos
        reg = regimen_absorcion(S0, eps, dt)
        suma_eps = math.fsum(castear(eps, dt).tolist())
        e_rel_inc = r["error_abs"] / abs(suma_eps)
        print(f"  ulp(S0)             : {reg['ulp']:.4e}  "
              f"(ulp/2 = {reg['mitad_ulp']:.4e}, ε máx = {reg['eps_max']:.4e})")
        print(f"  ε absorbidos (ε < ulp/2) : {100 * reg['frac_absorbidos']:.1f} %")
        print(f"  Error relativo sobre Σε  : {e_rel_inc:.3e}  "
              f"-> dígitos correctos del aporte neto: {digitos_significativos(e_rel_inc, dt):.1f}")

        filas.append([etiqueta(dt, S0), f"{r['valor']:.4f}", f"{r['referencia']:.4f}",
                      f"{r['monto_perdido']:+.3e}", f"{r['error_rel']:.3e}",
                      f"{r['digitos']:.1f}"])

    print("\nResumen comparativo:")
    imprimir_tabla(filas, ["Experimento", "Obtenido", "Referencia", "Monto perdido",
                           "Error rel.", "Dígitos"], ancho=22)

    # Validación de la referencia con aritmética decimal (sobre un tramo: es lenta)
    eps_v = eps[:100_000]
    print(f"\nValidación fsum vs Decimal (primeras {len(eps_v)} transacciones):")
    for dt, S0 in EXPERIMENTOS:
        d = abs(float(suma_referencia_decimal(S0, eps_v, dt)) - suma_referencia(S0, eps_v, dt))
        print(f"  {etiqueta(dt, S0)}: |fsum - decimal| = {d:.3e}")


# ---------------------------------------------------------------
# PARTE 2: Kahan, Neumaier, np.sum y barrido de N
# ---------------------------------------------------------------
def parte2(eps, archivo, mostrar):
    encabezado("PARTE 2: Suma de Kahan / Neumaier vs ingenua vs np.sum")
    barridos = {}
    for dt, S0 in EXPERIMENTOS:
        res = comparar_metodos(S0, eps, dt)
        print(f"\n{etiqueta(dt, S0)}, N = {len(eps)}")
        filas = [[nombre, f"{r['error_abs']:.3e}", f"{r['error_rel']:.3e}",
                  f"{r['digitos']:.1f}", f"{r['tiempo']:.2f} s"]
                 for nombre, r in res.items()]
        imprimir_tabla(filas, ["Método", "Error abs.", "Error rel.", "Dígitos", "Tiempo"], 20)

        barrido = barrido_errores(S0, eps, dt, completos=res)
        barridos[etiqueta(dt, S0)] = barrido

        print(f"\nEvolución del error absoluto vs N ({etiqueta(dt, S0)}):")
        columnas = ["N", "Ingenua", "Kahan", "Neumaier", "np.sum", "Pares (propia)"]
        filas_n = [[n] + [barrido[m][i] for m in columnas[1:]]
                   for i, n in enumerate(barrido["N"])]
        imprimir_tabla(filas_n, columnas, 16)

    graficar_barridos(barridos, archivo=archivo, mostrar=mostrar)
    print(f"\nGráfica guardada en: {archivo}")


# ---------------------------------------------------------------
# PARTE 3: cancelación en balances diferenciales
# ---------------------------------------------------------------
def _reporte_cuenta(c):
    """Tabla de vías y análisis de dígitos de una cuenta."""
    res = comparar_vias(c)
    filas = [[nombre, f"{r['valor']:.6f}", f"{r['error_abs']:.3e}",
              f"{r['error_rel']:.3e}", f"{r['digitos']:.1f}"] for nombre, r in res.items()]
    imprimir_tabla(filas, ["Vía", "ΔV obtenido", "Error abs.", "Error rel.", "Dígitos"], 38)

    a = analisis_digitos(c)
    print(f"\nVía A: dígitos correctos de Vfinal = {a['dig_Vfinal']:.2f}, "
          f"de ΔV = {a['dig_dV']:.2f}")
    print(f"       dígitos perdidos en la resta = {a['perdidos']:.2f}  "
          f"(teoría: log10(Vfinal/ΔV) = {a['log10(Vfinal/dV)']:.2f})")


def parte3(eps):
    encabezado("PARTE 3: Cancelación en balances (ΔV = Vfinal - V0)")

    # Caso del enunciado: V0 = 1e12 en float64
    c = crear_cuenta(eps, 1e12, np.float64)
    print(f"[float64, V0 = 1e12] ΔV de referencia = {c['dV_ref']:.6f}")
    _reporte_cuenta(c)

    print("\nEfecto del saldo base V0 (error relativo de ΔV, float64):")
    columnas, filas = barrido_V0(eps, (1e12, 1e13, 1e14), np.float64, {1e12: c})
    imprimir_tabla(filas, columnas, 16)

    # Caso complementario: float32 con V0 = 1e6
    c32 = crear_cuenta(eps, 1e6, np.float32)
    print(f"\n[float32, V0 = 1e6] ΔV de referencia = {c32['dV_ref']:.6f}")
    _reporte_cuenta(c32)


# ---------------------------------------------------------------
# PARTE 4 (apoyo): sensibilidad al orden de los datos
# ---------------------------------------------------------------
def parte4_orden(eps, n_orden):
    n = min(n_orden, len(eps))
    encabezado(f"PARTE 4 (apoyo): ¿reordenar los datos ayuda? (primeros N = {n})")
    for dt, S0 in EXPERIMENTOS:
        print(f"\n{etiqueta(dt, S0)}")
        filas = sensibilidad_orden(eps, S0, dt, n)
        imprimir_tabla(filas, ["Orden", "E_abs ingenua", "E_abs np.sum",
                               "E_rel ΔV Vía A", "E_rel ΔV Vía B"], 18)
    print("\nLectura: con el acumulador ya en la escala de S0, el ulp es el mismo sin importar\n"
          "el orden de los ε, así que reordenar no remedia la absorción (en float32 con\n"
          "S0 = 1e6 todos los ε < ulp/2 se pierden y el resultado es idéntico).\n"
          "Lo que sí corrige el problema es acumular los incrementos aparte (Vía B).")


def main():
    ap = argparse.ArgumentParser(description="Taller 1: El Ataque de los Centavos Fantasmas")
    ap.add_argument("--N", type=int, default=10**7, help="número de micro-transacciones")
    ap.add_argument("--N-orden", type=int, default=10**6, dest="n_orden",
                    help="cantidad de datos para la prueba de orden (por defecto 10^6)")
    ap.add_argument("--no-mostrar", action="store_true", help="no abrir la ventana de la gráfica")
    ap.add_argument("--salida", default="error_vs_N.png", help="archivo de la gráfica")
    args = ap.parse_args()

    if args.no_mostrar:
        plt.switch_backend("Agg")           # backend sin ventana (también sirve en servidores)

    encabezado("ENTORNO")
    info_entorno()
    eps = generar_micro_transacciones(args.N)       # semilla 2026
    print(f"\nN = {args.N} micro-transacciones en [1e-3, 1e-2], semilla 2026")

    parte1(eps)
    parte2(eps, args.salida, mostrar=not args.no_mostrar)
    parte3(eps)
    parte4_orden(eps, args.n_orden)


if __name__ == "__main__":
    main()
