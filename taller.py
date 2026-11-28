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
# MÓDULO 3: Valor de referencia y auditoría (Parte 1)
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
# PARTE 2: Suma de Kahan, comparativa y gráfica doble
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
  s_np_sum = float(
      np.sum(epsilons.astype(dtype), dtype=dtype, initial=dtype(S0))
  )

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
    ns: list[int] | np.ndarray | None = None,
) -> dict[str, list[float]]:
  if ns is None:
    ns = np.geomspace(10**3, 10**7, 13, dtype=int).tolist()

  err_ingenua, err_kahan, err_np = [], [], []
  for n in ns:
    n_int = int(n)
    sub_eps = epsilons[:n_int]
    res = comparar_metodos_suma(S0, sub_eps, dtype)
    err_ingenua.append(res["E_abs_ingenua"])
    err_kahan.append(res["E_abs_kahan"])
    err_np.append(res["E_abs_np_sum"])

  return {
      "ns": [int(n) for n in ns],
      "ingenua": err_ingenua,
      "kahan": err_kahan,
      "np_sum": err_np,
  }


def graficar_comparativa_doble_loglog(
    datos_f64: dict[str, list[float]],
    datos_f32: dict[str, list[float]],
    titulo_f64: str = "float64, S0 = 1e+12",
    titulo_f32: str = "float32, S0 = 1e+06",
    piso_cero: float = 1e-20,
    archivo_salida: str | None = "comparativa_float64_float32_loglog.png",
) -> None:
  """Genera una sola figura con dos paneles log-log: float64 (1e12) y float32 (1e6)."""
  col_ingenua = "#c94a72"  # Rosa frambuesa moderado
  col_npsum = "#7a4988"  # Morado medio
  col_kahan = "#4a235a"  # Morado oscuro / ciruela

  paneles = [
      (titulo_f64, datos_f64),
      (titulo_f32, datos_f32),
  ]

  fig, axes = plt.subplots(1, 2, figsize=(14, 5))

  for ax, (titulo, datos) in zip(axes, paneles):
    ns = datos["ns"]
    series = [
        ("Ingenua", datos["ingenua"], "-", "o", col_ingenua),
        ("np.sum", datos["np_sum"], "--", "s", col_npsum),
        ("Kahan", datos["kahan"], ":", "^", col_kahan),
    ]

    for nombre, valores, estilo, marcador, color in series:
      arr = np.asarray(valores, dtype=float)
      tuvo_cero = bool(np.any(arr <= 0.0))
      y_plot = np.where(arr > 0.0, arr, piso_cero)
      etiqueta = f"{nombre} (0 dibujado en el piso)" if tuvo_cero else nombre

      ax.plot(
          ns,
          y_plot,
          linestyle=estilo,
          marker=marcador,
          color=color,
          linewidth=1.8,
          markersize=6,
          label=etiqueta,
      )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(titulo)
    ax.set_xlabel("N (número de transacciones)")
    ax.set_ylabel("Error absoluto")
    ax.grid(True, which="both", linestyle="-", linewidth=0.5, alpha=0.35)
    ax.legend(loc="best", frameon=True)

  plt.tight_layout()
  if archivo_salida:
    plt.savefig(archivo_salida, dpi=300, bbox_inches="tight")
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
# EJECUCIÓN PRINCIPAL
# ==========================================
if __name__ == "__main__":
  epsilons = generar_microtransacciones(
      n=10_000_000, low=1e-3, high=1e-2, seed=2026
  )
  ns_muestreo = np.geomspace(10**3, 10**7, 13, dtype=int).tolist()

  print("=== PARTE 1: Auditoría de pérdida de precisión ===")
  casos_p1 = [
      ("Caso (i): S0 = 1e12 (float64)", 1e12, np.float64),
      ("Caso (ii): S0 = 1e6 (float32)", 1e6, np.float32),
  ]
  for nombre, s0, dt in casos_p1:
    res_p1 = auditar_caso(nombre, s0, epsilons, dt)
    print(f"\n  [{nombre}]")
    for k, v in res_p1.items():
      if k != "caso":
        print(f"    {k}: {v}")

  print("\n=== PARTE 2: Comparación de métodos (N = 10^7) ===")
  comp_f64 = comparar_metodos_suma(1e12, epsilons, np.float64)
  comp_f32 = comparar_metodos_suma(1e6, epsilons, np.float32)

  for etiqueta, comp in [
      ("float64, S0 = 1e12", comp_f64),
      ("float32, S0 = 1e6", comp_f32),
  ]:
    print(f"\n  [{etiqueta}]")
    for k, v in comp.items():
      print(f"    {k}: {v}")

  evol_f64 = evolucion_error_por_n(1e12, epsilons, np.float64, ns=ns_muestreo)
  evol_f32 = evolucion_error_por_n(1e6, epsilons, np.float32, ns=ns_muestreo)

  print("\n  Tabla de evolución del error absoluto por N:")
  for i, n_val in enumerate(ns_muestreo):
    print(
        f"    N={n_val:<8} | f64(Ing={evol_f64['ingenua'][i]:.2e}, "
        f"np={evol_f64['np_sum'][i]:.2e}, Kah={evol_f64['kahan'][i]:.2e}) | "
        f"f32(Ing={evol_f32['ingenua'][i]:.2e}, "
        f"np={evol_f32['np_sum'][i]:.2e}, Kah={evol_f32['kahan'][i]:.2e})"
    )

  graficar_comparativa_doble_loglog(
      datos_f64=evol_f64,
      datos_f32=evol_f32,
      titulo_f64="float64, S0 = 1e+12",
      titulo_f32="float32, S0 = 1e+06",
      piso_cero=1e-20,
      archivo_salida="comparativa_float64_float32_loglog.png",
  )

  print("\n=== PARTE 3: Cancelación en balances (V0 = 1e12, float64) ===")
  res_p3 = evaluar_variacion_neta(1e12, epsilons, np.float64)
  for k, v in res_p3.items():
    print(f"  {k}: {v}")