"""
graficas.py
Gráfica log-log del error absoluto vs N para los distintos métodos.
"""
import matplotlib.pyplot as plt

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
