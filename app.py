"""
Asistente conversacional RAG sobre calidad y exportación de café colombiano.

Uso:
    python app.py
Escribe tus preguntas; escribe 'salir' para terminar.
Requiere haber ejecutado antes: python ingesta.py
"""
import re

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from prompt import NOMBRE_ASISTENTE, construir_system_prompt
from utils.load_model import cargar_llm

load_dotenv()

print("Cargando modelo de embeddings y base vectorial...")
from tools import TOOLS  # noqa: E402  (se importa aquí para mostrar el mensaje de carga antes)

tools_por_nombre = {t.name: t for t in TOOLS}  # nombre -> tool, para ejecutar la que pida el LLM
MAX_PASOS = 6        # máximo de rondas LLM <-> tools por pregunta (evita ciclos infinitos)
MAX_HISTORIAL = 6    # mensajes de conversación que se recuerdan (3 preguntas + 3 respuestas)


def resumir_fuentes(nombre_tool: str, resultado: str) -> str:
    """Extrae del resultado de una tool las fuentes que devolvió, para la traza."""
    if nombre_tool == "buscar_en_documentos":
        citas = re.findall(r"Documento: (\S+) \| Pág\. (\d+)", resultado)
        return ", ".join(f"{doc} p.{pag}" for doc, pag in citas) or "sin fragmentos"
    if nombre_tool == "buscar_en_web":
        urls = re.findall(r"URL: (\S+)", resultado)
        return ", ".join(urls) or "sin resultados"
    if nombre_tool == "evaluar_lote_exportacion":
        return "cálculo local según Resolución 02 de 2016"
    return "-"


def responder(llm, historial, pregunta: str) -> str:
    """Ejecuta el ciclo del agente: el LLM pide tools hasta que puede responder."""
    mensajes = [SystemMessage(construir_system_prompt())] + historial + [HumanMessage(pregunta)]
    consulto_documentos = False  # para hacer cumplir la regla "documentos primero"

    for paso in range(1, MAX_PASOS + 1):
        # 1. El LLM decide: responder directamente o pedir una o más tools
        respuesta = llm.invoke(mensajes)
        mensajes.append(respuesta)  # la petición del LLM debe quedar en el historial

        if not respuesta.tool_calls:
            return respuesta.content  # 3. Ya no pide tools: esta es la respuesta final

        # 2. Ejecutar cada tool pedida y devolverle el resultado con un ToolMessage
        for tool_call in respuesta.tool_calls:
            nombre, argumentos = tool_call["name"], tool_call["args"]

            # --- TRAZABILIDAD (sección 3.4 del taller) ---
            print(f"\n  [TRAZA] Paso {paso} -> tool: {nombre}")
            print(f"          argumentos: {argumentos}")

            # --- REGLA EN CÓDIGO: no se permite la web sin consultar antes los documentos ---
            if nombre == "buscar_en_web" and not consulto_documentos:
                resultado = ("BLOQUEADO por el sistema: antes de buscar en la web debes llamar a "
                             "buscar_en_documentos para esta pregunta.")
                print("          [BLOQUEADA] primero debe consultar los documentos")
                mensajes.append(ToolMessage(content=resultado, tool_call_id=tool_call["id"]))
                continue

            tool_elegida = tools_por_nombre.get(nombre)
            if tool_elegida is None:
                resultado = f"Error: la herramienta '{nombre}' no existe."
            else:
                try:
                    resultado = tool_elegida.invoke(argumentos)
                except Exception as e:  # una tool que falla no debe tumbar el asistente
                    resultado = f"Error al ejecutar {nombre}: {e}"

            if nombre == "buscar_en_documentos":
                consulto_documentos = True

            print(f"          fuentes: {resumir_fuentes(nombre, str(resultado))}")
            mensajes.append(ToolMessage(content=str(resultado), tool_call_id=tool_call["id"]))

    return "No pude completar la respuesta: se alcanzó el máximo de pasos con herramientas."


def main():
    llm = cargar_llm(max_tokens=4096, reasoning_effort="medium").bind_tools(TOOLS)
    historial = []

    print("=" * 70)
    print(f"{NOMBRE_ASISTENTE} - Asistente de calidad y exportación de café colombiano")
    print("Escribe tu pregunta. Para terminar escribe 'salir'.")
    print("=" * 70)

    while True:
        try:
            pregunta = input("\nTú> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not pregunta:
            continue
        if pregunta.lower() in {"salir", "exit", "quit"}:
            break

        try:
            texto = responder(llm, historial, pregunta)
        except Exception as e:  # p. ej. límite de uso de Groq (error 429)
            print(f"\n[ERROR] {e}")
            continue

        print(f"\n{NOMBRE_ASISTENTE}> {texto}")

        # Se guardan solo la pregunta y la respuesta final (no los resultados de las tools),
        # para que el contexto no crezca demasiado y no se agoten los límites de tokens de Groq.
        historial += [HumanMessage(pregunta), AIMessage(texto)]
        historial = historial[-MAX_HISTORIAL:]

    print(f"\n{NOMBRE_ASISTENTE}> ¡Hasta luego!")


if __name__ == "__main__":
    main()