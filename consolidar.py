"""
consolidar.py — junta todos los módulos en UN solo archivo (Taller1_Fuente.py).
Uso: python consolidar.py
Quita las importaciones entre módulos, las autopruebas (bloques
`if __name__ == "__main__"` de cada módulo) y reúne los imports al inicio.
"""
import re

ORDEN = ["utilidades", "modulo1_absorcion", "modulo2_kahan",
         "modulo3_cancelacion", "graficas", "main"]
LOCALES = "|".join(ORDEN)
RE_IMPORT_LOCAL = re.compile(rf"^from ({LOCALES}) import (\([^)]*\)|[^\n]*)\n", re.M)
RE_DOCSTRING = re.compile(r'^\s*"""(.*?)"""\n', re.S)

imports, cuerpos = [], []
for nombre in ORDEN:
    src = open(f"{nombre}.py", encoding="utf-8").read()
    if nombre != "main":                       # autopruebas fuera; main se conserva
        src = src.split('if __name__ == "__main__":')[0]
    m = RE_DOCSTRING.match(src)                # docstring de módulo -> comentario
    cabecera = ""
    if m:
        lineas = [l for l in m.group(1).strip().splitlines() if l.strip()]
        cabecera = "\n".join("# " + l for l in lineas) + "\n"
        src = src[m.end():]
    src = RE_IMPORT_LOCAL.sub("", src)         # imports entre módulos
    for linea in re.findall(r"^(?:import|from) [^\n]*\n", src, re.M):
        if linea not in imports:
            imports.append(linea)              # imports externos, sin repetir
    src = re.sub(r"^(?:import|from) [^\n]*\n", "", src, flags=re.M)
    barra = "# " + "=" * 68
    cuerpos.append(f"{barra}\n# MÓDULO: {nombre}\n{barra}\n{cabecera}\n{src.strip()}\n")

salida = ("# Taller 1: El Ataque de los Centavos Fantasmas — código fuente consolidado\n"
          + "".join(imports) + "\n\n" + "\n\n".join(cuerpos))
open("Taller1_Fuente.py", "w", encoding="utf-8").write(salida)
print("Generado Taller1_Fuente.py")
