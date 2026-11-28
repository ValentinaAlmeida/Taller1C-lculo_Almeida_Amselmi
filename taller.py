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
) -> np.ndarray:
    np.random.seed(seed)
    return np.random.uniform(low=low, high=high, size=n)


# ==========================================
# MÓDULO 2: Función suma_ingenua
# ==========================================
def suma_ingenua(S0: float, epsilons: np.ndarray, dtype) -> np.number:
    total = dtype(S0)
    for eps in epsilons:
        total = dtype(total + dtype(eps))
    return total


# ==========================================
# MÓDULO 3: Valor de referencia y auditoría
# ==========================================
def valor_referencia_fsum(S0: float, epsilons: np.ndarray) -> float:
    suma_incrementos = math.fsum(epsilons.tolist())
    return math.fsum([float(S0), suma_incrementos])


def auditar_caso(nombre: str, S0: float, epsilons: np.ndarray, dtype) -> dict:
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
        "S0": S0,
        "S_hat": s_hat,
        "S_ref": s_ref,
        "monto_perdido_con_signo": diferencia_con_signo,
        "E_abs": error_abs,
        "digitos_significativos_aprox": digitos_conservados,
    }


# ==========================================
# PARTE 2: Suma de Kahan y comparativa
# ==========================================
def suma_kahan(S0: float, epsilons: np.ndarray, dtype) -> np.number:
    suma = dtype(S0)
    c = dtype(0.0)
    for eps in epsilons:
        y = dtype(dtype(eps) - c)
        t = dtype(suma + y)
        c = dtype(dtype(t - suma) - y)
        suma = t
    return suma


def comparar_metodos_suma(S0: float, epsilons: np.ndarray, dtype) -> dict:
    s_ref = valor_referencia_fsum(S0, epsilons)

    s_ingenua = float(suma_ingenua(S0, epsilons, dtype))
    s_kahan = float(suma_kahan(S0, epsilons, dtype))
    s_np_sum = float(np.sum(epsilons.astype(dtype), dtype=dtype, initial=dtype(S0)))

    return {
        "S0": S0,
        "dtype": np.dtype(dtype).name,
        "S_ref": s_ref,
        "S_ingenua": s_ingenua,
        "E_abs_ingenua": abs(s_ingenua - s_ref),
        "S_kahan": s_kahan,
        "E_abs_kahan": abs(s_kahan - s_ref),
        "S_np_sum": s_np_sum,
        "E_abs_np_sum": abs(s_np_sum - s_ref),
    }


def evolucion_error_por_n(
    S0: float,
    epsilons: np.ndarray,
    dtype,
    ns: list[int] | None = None,
) -> dict[str, list[float]]:
    if ns is None:
        ns = [10**3, 10**4, 10**5, 10**6, 10**7]

    err_ingenua, err_kahan, err_np = [], [], []
    for n in ns:
        sub_eps = epsilons[:n]
        res = comparar_metodos_suma(S0, sub_eps, dtype)
        err_ingenua.append(max(res["E_abs_ingenua"], 1e-30))
        err_kahan.append(max(res["E_abs_kahan"], 1e-30))
        err_np.append(max(res["E_abs_np_sum"], 1e-30))

    return {
        "ns": ns,
        "ingenua": err_ingenua,
        "kahan": err_kahan,
        "np_sum": err_np,
    }


def graficar_error_loglog(
    datos_evolucion: dict[str, list[float]],
    titulo: str = "Evolución del Error Absoluto vs. N (escala log-log)",
    archivo_salida: str | None = "error_loglog_parte2.png",
) -> None:
    ns = datos_evolucion["ns"]
    plt.figure(figsize=(8, 5))
    plt.loglog(ns, datos_evolucion["ingenua"], marker="o", label="suma_ingenua")
    plt.loglog(ns, datos_evolucion["kahan"], marker="s", label="suma_kahan")
    plt.loglog(ns, datos_evolucion["np_sum"], marker="^", label="np.sum()")

    plt.title(titulo)
    plt.xlabel("Número de transacciones (N)")
    plt.ylabel("Error absoluto E_abs")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    if archivo_salida:
        plt.savefig(archivo_salida, dpi=150)
    plt.show()
    plt.close()


# ==========================================
# PARTE 3: Cancelación en balances diferenciales
# ==========================================
def delta_v_referencia(epsilons: np.ndarray) -> float:
    return math.fsum(epsilons.tolist())


def via_a_inestable(V0: float, epsilons: np.ndarray, dtype) -> float:
    v_final = suma_ingenua(V0, epsilons, dtype)
    return float(dtype(v_final - dtype(V0)))


def via_b_estable(V0: float, epsilons: np.ndarray, dtype) -> float:
    delta_acumulado = float(suma_kahan(0.0, epsilons, dtype))
    v_final = float(dtype(dtype(V0) + dtype(delta_acumulado)))
    return float(dtype(v_final - dtype(V0)))


def evaluar_variacion_neta(V0: float, epsilons: np.ndarray, dtype) -> dict:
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
    epsilons = generar_microtransacciones(n=10_000_000, low=1e-3, high=1e-2, seed=2026)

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

    evol = evolucion_error_por_n(1e12, epsilons, np.float64)
    print("\nEvolución del error por N (S0 = 1e12, float64):")
    for i, n_val in enumerate(evol["ns"]):
        print(
            f"  N={n_val:<8} | ingenua={evol['ingenua'][i]:.4e} "
            f"| kahan={evol['kahan'][i]:.4e} | np.sum={evol['np_sum'][i]:.4e}"
        )

    graficar_error_loglog(evol, titulo="Parte 2: Error Absoluto vs N (S0=1e12, float64)")

    print("\n=== PARTE 3: Cancelación en balances (V0 = 1e12, float64) ===")
    res_p3 = evaluar_variacion_neta(1e12, epsilons, np.float64)
    for k, v in res_p3.items():
        print(f"  {k}: {v}")