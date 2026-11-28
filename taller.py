import math
import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# MÓDULO 1: Semilla y generación de datos
# ==========================================
def generar_microtransacciones(
    n: int = 10_000_000,
    low: float = 1e-3,
    high: float = 1e-2,
    seed: int = 2026,
    orden: str = "none",
) -> np.ndarray:
    """Genera N micro-transacciones y opcionalmente las ordena ('none', 'asc', 'desc')."""
    np.random.seed(seed)
    eps = np.random.uniform(low=low, high=high, size=n)

    if orden == "asc":
        return np.sort(eps)
    if orden == "desc":
        return np.sort(eps)[::-1]
    return eps


# ==========================================
# MÓDULO 2: Función suma_ingenua
# ==========================================
def suma_ingenua(S0: float, epsilons: np.ndarray, dtype) -> np.number:
    """Suma secuencial casteando a `dtype` en cada paso (expuesta a absorción si ulp > eps)."""
    total = dtype(S0)
    for eps in epsilons:
        total = dtype(total + dtype(eps))
    return total


# ==========================================
# MÓDULO 3: Valor de referencia y auditoría
# ==========================================
def valor_referencia_fsum(S0: float, epsilons: np.ndarray) -> float:
    """Calcula la referencia de alta precisión con math.fsum (algoritmo de Shewchuk)."""
    suma_incrementos = math.fsum(epsilons.tolist())
    return math.fsum([float(S0), suma_incrementos])


def auditar_caso(nombre: str, S0: float, epsilons: np.ndarray, dtype) -> dict:
    """Compara suma_ingenua contra math.fsum y estima dígitos significativos conservados."""
    s_hat = float(suma_ingenua(S0, epsilons, dtype))
    s_ref = valor_referencia_fsum(S0, epsilons)

    diferencia_con_signo = s_hat - s_ref
    error_abs = abs(diferencia_con_signo)

    if error_abs == 0.0:
        digitos_conservados = float("inf")
    else:
        digitos_conservados = max(0.0, -math.log10(error_abs / abs(s_ref)))

    return {
        "caso": nombre,
        "dtype": np.dtype(dtype).name,
        "ulp_aprox_S0": float(np.spacing(dtype(S0))),
        "S0": S0,
        "S_hat": s_hat,
        "S_ref": s_ref,
        "monto_perdido_con_signo": diferencia_con_signo,
        "E_abs": error_abs,
        "digitos_significativos_aprox": digitos_conservados,
    }


# ==========================================
# PARTE 2: Kahan, Neumaier, pares y comparativa
# ==========================================
def suma_kahan(S0: float, epsilons: np.ndarray, dtype) -> np.number:
    """Suma compensada clásica de Kahan en el `dtype` indicado."""
    suma = dtype(S0)
    c = dtype(0.0)
    for eps in epsilons:
        y = dtype(dtype(eps) - c)
        t = dtype(suma + y)
        c = dtype(dtype(t - suma) - y)
        suma = t
    return suma


def suma_neumaier(S0: float, epsilons: np.ndarray, dtype) -> np.number:
    """Suma compensada de Neumaier (Kahan-Babuška) robusta ante sumandos mayores que la suma."""
    suma = dtype(S0)
    c = dtype(0.0)
    for eps in epsilons:
        x = dtype(eps)
        t = dtype(suma + x)
        if abs(suma) >= abs(x):
            c = dtype(c + dtype(dtype(suma - t) + x))
        else:
            c = dtype(c + dtype(dtype(x - t) + suma))
        suma = t
    return dtype(suma + c)


def suma_por_pares(epsilons: np.ndarray, dtype, umbral_bloque: int = 64) -> np.number:
    """Suma jerárquica divide y vencerás con cota de error O(log2(N) * u)."""
    arr = epsilons.astype(dtype, copy=False)
    n = len(arr)
    if n == 0:
        return dtype(0.0)
    if n <= umbral_bloque:
        acc = dtype(0.0)
        for v in arr:
            acc = dtype(acc + v)
        return acc
    mid = n // 2
    izq = suma_por_pares(arr[:mid], dtype, umbral_bloque)
    der = suma_por_pares(arr[mid:], dtype, umbral_bloque)
    return dtype(izq + der)


def comparar_metodos_suma(S0: float, epsilons: np.ndarray, dtype) -> dict:
    """Compara suma_ingenua, suma_kahan, suma_neumaier y np.sum() frente a math.fsum."""
    s_ref = valor_referencia_fsum(S0, epsilons)

    s_ingenua = float(suma_ingenua(S0, epsilons, dtype))
    s_kahan = float(suma_kahan(S0, epsilons, dtype))
    s_neumaier = float(suma_neumaier(S0, epsilons, dtype))
    s_np_sum = float(np.sum(epsilons.astype(dtype), dtype=dtype, initial=dtype(S0)))

    return {
        "S0": S0,
        "dtype": np.dtype(dtype).name,
        "S_ref": s_ref,
        "S_ingenua": s_ingenua,
        "E_abs_ingenua": abs(s_ingenua - s_ref),
        "S_kahan": s_kahan,
        "E_abs_kahan": abs(s_kahan - s_ref),
        "S_neumaier": s_neumaier,
        "E_abs_neumaier": abs(s_neumaier - s_ref),
        "S_np_sum": s_np_sum,
        "E_abs_np_sum": abs(s_np_sum - s_ref),
    }


def evolucion_error_por_n(
    S0: float,
    epsilons: np.ndarray,
    dtype,
    ns: list[int] | None = None,
) -> dict[str, list[float]]:
    """Calcula los errores absolutos reales para distintos tamaños N."""
    if ns is None:
        ns = [10**3, 10**4, 10**5, 10**6, 10**7]

    err_ingenua, err_kahan, err_neumaier, err_np = [], [], [], []
    for n in ns:
        sub_eps = epsilons[:n]
        res = comparar_metodos_suma(S0, sub_eps, dtype)
        err_ingenua.append(res["E_abs_ingenua"])
        err_kahan.append(res["E_abs_kahan"])
        err_neumaier.append(res["E_abs_neumaier"])
        err_np.append(res["E_abs_np_sum"])

    return {
        "ns": ns,
        "ingenua": err_ingenua,
        "kahan": err_kahan,
        "neumaier": err_neumaier,
        "np_sum": err_np,
    }


def graficar_ambos_escenarios_loglog(
    datos_f64: dict[str, list[float]],
    datos_f32: dict[str, list[float]],
    archivo_salida: str | None = "error_loglog_ambos.png",
    piso_cero: float = 1e-30,
) -> None:
    """Grafica en escala log-log ambos escenarios (float64 y float32) lado a lado."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    paneles = [
        (axes[0], datos_f64, "Escenario (i): S0 = 1e12 (float64)"),
        (axes[1], datos_f32, "Escenario (ii): S0 = 1e6 (float32)"),
    ]
    series = [
        ("ingenua", "o", "suma_ingenua"),
        ("kahan", "s", "suma_kahan"),
        ("neumaier", "d", "suma_neumaier"),
        ("np_sum", "^", "np.sum()"),
    ]

    for ax, datos, subtitulo in paneles:
        ns = datos["ns"]
        for clave, marcador, etiqueta in series:
            vals = [max(v, piso_cero) if v == 0.0 else v for v in datos[clave]]
            ax.loglog(ns, vals, marker=marcador, label=etiqueta)

        ax.set_title(subtitulo)
        ax.set_xlabel("Número de transacciones (N)")
        ax.set_ylabel(f"Error absoluto E_abs (0.0 en piso {piso_cero:.0e})")
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend()

    plt.suptitle("Evolución del Error Absoluto vs. N (escala log-log)")
    plt.tight_layout()

    if archivo_salida:
        plt.savefig(archivo_salida, dpi=150)
    plt.show()
    plt.close()


# ==========================================
# PARTE 3: Cancelación en balances diferenciales
# ==========================================
def delta_v_referencia(epsilons: np.ndarray) -> float:
    """Variación neta de referencia calculada con math.fsum."""
    return math.fsum(epsilons.tolist())


def via_a_inestable(V0: float, epsilons: np.ndarray, dtype) -> float:
    """Vía A (inestable): suma secuencialmente sobre V0 y luego resta V0."""
    v_final = suma_ingenua(V0, epsilons, dtype)
    return float(dtype(v_final - dtype(V0)))


def via_b_estable(V0: float, epsilons: np.ndarray, dtype) -> float:
    """Vía B (estable): acumula incrementos desde 0.0 con Neumaier sin sumar/restar V0."""
    delta_acumulado = suma_neumaier(0.0, epsilons, dtype)
    return float(delta_acumulado)


def evaluar_variacion_neta(V0: float, epsilons: np.ndarray, dtype) -> dict:
    """Evalúa el error relativo de dV para Vía A y Vía B."""
    dv_ref = delta_v_referencia(epsilons)
    dv_a = via_a_inestable(V0, epsilons, dtype)
    dv_b = via_b_estable(V0, epsilons, dtype)

    e_rel_a = abs(dv_a - dv_ref) / abs(dv_ref)
    e_rel_b = abs(dv_b - dv_ref) / abs(dv_ref)

    return {
        "V0": V0,
        "dtype": np.dtype(dtype).name,
        "dV_ref": dv_ref,
        "dV_via_A": dv_a,
        "E_rel_via_A": e_rel_a,
        "dV_via_B": dv_b,
        "E_rel_via_B": e_rel_b,
    }


# ==========================================
# PRUEBA EN CONSOLA
# ==========================================
if __name__ == "__main__":
    epsilons = generar_microtransacciones(
        n=10_000_000, low=1e-3, high=1e-2, seed=2026, orden="none"
    )

    print("=== PARTE 1: Auditoría de pérdida de precisión ===")
    casos_p1 = [
        ("Caso (i): S0 = 1e12 (float64)", 1e12, np.float64),
        ("Caso (ii): S0 = 1e6 (float32)", 1e6, np.float32),
    ]
    for nombre, s0, dt in casos_p1:
        res_p1 = auditar_caso(nombre, s0, epsilons, dt)
        for k, v in res_p1.items():
            print(f"  {k}: {v}")

    print("\n=== PARTE 2: Comparación de métodos (S0 = 1e12, float64) ===")
    comp_p2 = comparar_metodos_suma(1e12, epsilons, np.float64)
    for k, v in comp_p2.items():
        print(f"  {k}: {v}")

    evol_f64 = evolucion_error_por_n(1e12, epsilons, np.float64)
    evol_f32 = evolucion_error_por_n(1e6, epsilons, np.float32)

    print("\nEvolución del error por N (S0 = 1e12, float64):")
    for i, n_val in enumerate(evol_f64["ns"]):
        print(
            f"  N={n_val:<8} | ingenua={evol_f64['ingenua'][i]:.4e} "
            f"| kahan={evol_f64['kahan'][i]:.4e} | neumaier={evol_f64['neumaier'][i]:.4e} "
            f"| np.sum={evol_f64['np_sum'][i]:.4e}"
        )

    graficar_ambos_escenarios_loglog(evol_f64, evol_f32)

    print("\n=== PARTE 3: Cancelación en balances ===")
    for desc, v0_val, dt in [
        ("V0 = 1e12 (float64)", 1e12, np.float64),
        ("V0 = 1e6 (float32)", 1e6, np.float32),
    ]:
        print(f"-- {desc} --")
        res_p3 = evaluar_variacion_neta(v0_val, epsilons, dt)
        for k, v in res_p3.items():
            print(f"  {k}: {v}")

    print("\n=== SENSIBILIDAD AL ORDEN EN FLOAT32 (V0 = 1e6) ===")
    for modo in ("none", "asc", "desc"):
        eps_ord = generar_microtransacciones(
            n=10_000_000, low=1e-3, high=1e-2, seed=2026, orden=modo
        )
        res_ord = evaluar_variacion_neta(1e6, eps_ord, np.float32)
        print(
            f"  orden={modo:<4} | via_A={res_ord['dV_via_A']} "
            f"(E_rel={res_ord['E_rel_via_A']:.4e}) | via_B={res_ord['dV_via_B']} "
            f"(E_rel={res_ord['E_rel_via_B']:.4e})"
        )