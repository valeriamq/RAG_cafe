from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_tavily import TavilySearch

from utils.embeddings import cargar_modelo_embeddings
from utils.retrieval import cargar_vector_store

load_dotenv()  # carga TAVILY_API_KEY y GROQ_API_KEY del .env

# Se cargan UNA sola vez, al importar este módulo (no en cada llamada a la tool).
_embeddings = cargar_modelo_embeddings()
_vector_store = cargar_vector_store(_embeddings)
_tavily = TavilySearch(max_results=3)

TOP_K = 4


# ---------------------------------------------------------------------------
# Tool 1: búsqueda en los documentos (PDFs)
# ---------------------------------------------------------------------------
@tool("buscar_en_documentos")
def buscar_en_documentos(consulta: str) -> str:
    """Busca información en la colección de documentos PDF sobre calidad y exportación
    del café colombiano: la Resolución 02 de 2016 del Comité Nacional de Cafeteros
    (normas de calidad del café verde para exportación: humedad, defectos, mallas,
    marcación) y artículos técnicos de Cenicafé (calidad física, factor de rendimiento,
    calidad en taza y catación, causas y prevención de defectos).
    Usa esta herramienta SIEMPRE PRIMERO, antes que cualquier otra fuente.

    Args:
        consulta: términos de búsqueda, preferiblemente con vocabulario técnico
            (ej. "humedad máxima café excelso exportación").
    """
    resultados = _vector_store.similarity_search_with_score(consulta, k=TOP_K)

    if not resultados:
        return "No se encontraron fragmentos relevantes en los documentos."

    bloques = []
    for i, (doc, distancia) in enumerate(resultados, 1):
        bloques.append(
            f"[Fragmento {i}] Documento: {doc.metadata['documento']} | "
            f"Pág. {doc.metadata['pagina']} | Distancia: {distancia:.3f}\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(bloques)


# ---------------------------------------------------------------------------
# Tool 2: búsqueda en internet (Tavily)
# ---------------------------------------------------------------------------
@tool("buscar_en_web")
def buscar_en_web(consulta: str) -> str:
    """Busca información en internet con Tavily. Úsala SOLO cuando buscar_en_documentos
    no haya devuelto información suficiente para responder la pregunta (por ejemplo,
    precios actuales, noticias, datos recientes o temas que no cubren los PDFs).
    La información obtenida es EXTERNA a los documentos.

    Args:
        consulta: términos de búsqueda para internet.
    """
    respuesta = _tavily.invoke({"query": consulta})
    resultados = respuesta.get("results", []) if isinstance(respuesta, dict) else []

    if not resultados:
        return "La búsqueda web no devolvió resultados."

    bloques = []
    for i, r in enumerate(resultados, 1):
        bloques.append(
            f"[Resultado web {i}] {r.get('title', 'Sin título')}\n"
            f"URL: {r.get('url', '?')}\n"
            f"{r.get('content', '')[:800]}"
        )
    return "[FUENTE EXTERNA - WEB]\n\n" + "\n\n---\n\n".join(bloques)


# ---------------------------------------------------------------------------
# Tool 3 (propia): evaluar si un lote cumple la norma de exportación
# Basada en la Resolución 02 de 2016 del Comité Nacional de Cafeteros
# ---------------------------------------------------------------------------
LIMITE_HUMEDAD = 12.5          # Art. 3.1
LIMITE_FALTAS = 24             # Art. 3.2, por 500 g de muestra
HUMEDAD_MIN_OTRAS = 8.0        # Art. 4, parágrafo primero
LIMITE_BAJO_MALLA_14 = 5.0     # Art. 2 (tolerancia)
MINIMO_SOBRE_MALLA_15 = 50.0   # Art. 2


@tool("evaluar_lote_exportacion")
def evaluar_lote_exportacion(
    humedad: float,
    granos_grupo1: int = 0,
    granos_grupo1_parciales: int = 0,
    granos_grupo2: int = 0,
    granos_broca_leve: int = 0,
    porcentaje_bajo_malla14: float | None = None,
    porcentaje_sobre_malla15: float | None = None,
) -> str:
    """Evalúa si una muestra de 500 g de café verde cumple la norma de exportación
    como Café Excelso según la Resolución 02 de 2016: convierte los granos defectuosos
    en faltas con la tabla de equivalencias y verifica humedad, faltas y mallas.
    Úsala cuando el usuario dé datos medidos de un lote o muestra (humedad, conteo de
    granos defectuosos, porcentajes de malla) y pregunte si es exportable o cuántas
    faltas tiene.

    Args:
        humedad: humedad del café en porcentaje (ej. 11.5).
        granos_grupo1: granos negros, vinagres, reposados, cardenillos o ámbar (1 grano = 1 falta).
        granos_grupo1_parciales: granos parcialmente negros, vinagres o cardenillos (2 granos = 1 falta).
        granos_grupo2: granos mordidos/cortados, picados por insecto, malformados, inmaduros,
            aplastados, decolorados, flojos o sobresecados (5 granos = 1 falta).
        granos_broca_leve: granos ligeramente picados por broca (10 granos = 1 falta).
        porcentaje_bajo_malla14: % de granos que pasan bajo la malla 14 (opcional).
        porcentaje_sobre_malla15: % de granos retenidos sobre la malla 15 (opcional).
    """
    # 1. Conversión de granos a faltas (tabla de equivalencias, Art. 3.2)
    f_g1 = granos_grupo1 * 1.0
    f_g1p = granos_grupo1_parciales / 2
    f_g2 = granos_grupo2 / 5
    f_broca = granos_broca_leve / 10
    total_faltas = f_g1 + f_g1p + f_g2 + f_broca

    # 2. Verificación de cada requisito
    incumplimientos = []
    if humedad > LIMITE_HUMEDAD:
        incumplimientos.append(f"humedad {humedad}% supera el máximo de {LIMITE_HUMEDAD}% (Art. 3.1)")
    if total_faltas > LIMITE_FALTAS:
        incumplimientos.append(f"{total_faltas:.1f} faltas superan el máximo de {LIMITE_FALTAS} por 500 g (Art. 3.2)")
    if porcentaje_bajo_malla14 is not None and porcentaje_bajo_malla14 > LIMITE_BAJO_MALLA_14:
        incumplimientos.append(f"{porcentaje_bajo_malla14}% bajo malla 14 supera la tolerancia de {LIMITE_BAJO_MALLA_14}% (Art. 2)")
    if porcentaje_sobre_malla15 is not None and porcentaje_sobre_malla15 < MINIMO_SOBRE_MALLA_15:
        incumplimientos.append(f"{porcentaje_sobre_malla15}% sobre malla 15 no alcanza el mínimo de {MINIMO_SOBRE_MALLA_15}% (Art. 2)")

    # 3. Veredicto
    if not incumplimientos:
        veredicto = ("EXPORTABLE COMO CAFÉ EXCELSO. Debe marcarse 'Excelso' seguido de "
                     "'Café de Colombia' y recibe certificado de calidad de la FNC.")
    elif HUMEDAD_MIN_OTRAS <= humedad <= LIMITE_HUMEDAD:
        veredicto = ("NO cumple como Excelso, pero puede exportarse como 'otras calidades' (Art. 4): "
                     "marcado 'Producto de Colombia' con número de lote OIC, sin certificado de calidad.")
    else:
        veredicto = (f"NO EXPORTABLE: la humedad ({humedad}%) está fuera del rango permitido "
                     f"de {HUMEDAD_MIN_OTRAS}% a {LIMITE_HUMEDAD}% incluso para otras calidades (Art. 4).")

    lineas = [
        "Evaluación según Resolución 02 de 2016 (muestra de 500 g):",
        f"- Faltas Grupo I: {granos_grupo1} granos -> {f_g1:.1f}",
        f"- Faltas Grupo I parciales: {granos_grupo1_parciales} granos -> {f_g1p:.1f}",
        f"- Faltas Grupo II: {granos_grupo2} granos -> {f_g2:.1f}",
        f"- Faltas broca leve: {granos_broca_leve} granos -> {f_broca:.1f}",
        f"- TOTAL FALTAS: {total_faltas:.1f} (máximo {LIMITE_FALTAS})",
        f"- Humedad: {humedad}% (máximo {LIMITE_HUMEDAD}%)",
    ]
    if incumplimientos:
        lineas.append("Incumplimientos: " + "; ".join(incumplimientos))
    lineas.append(f"VEREDICTO: {veredicto}")
    lineas.append("Nota: olor, color, prueba de taza e infestación (Art. 3.3 a 3.6) requieren "
                  "evaluación física y no se verifican con esta herramienta.")
    return "\n".join(lineas)


# Lista de tools que usará el agente (Fase 5)
TOOLS = [buscar_en_documentos, buscar_en_web, evaluar_lote_exportacion]


if __name__ == "__main__":
    casos = [
        # Caso A: cumple todo -> Excelso. Faltas: 10 + 6/2 + 25/5 + 30/10 = 21
        {"humedad": 11.8, "granos_grupo1": 10, "granos_grupo1_parciales": 6,
         "granos_grupo2": 25, "granos_broca_leve": 30},
        # Caso B: 30 faltas -> no Excelso, pero humedad OK -> otras calidades
        {"humedad": 11.0, "granos_grupo1": 20, "granos_grupo2": 50},
        # Caso C: humedad 13% -> no exportable
        {"humedad": 13.0, "granos_grupo1": 5},
    ]
    for i, caso in enumerate(casos, 1):
        print("=" * 70)
        print(f"CASO {i}: {caso}")
        print("=" * 70)
        print(evaluar_lote_exportacion.invoke(caso))
        print()
