"""
Ingesta de documentos: PDFs -> páginas -> chunks -> embeddings -> ChromaDB.

Se ejecuta UNA vez (o cuando cambien los PDFs / el chunking / el modelo):
    python ingesta.py

El asistente (app.py) solo ABRE la base ya creada; no vuelve a procesar los PDFs.
"""
import os

from utils.load_documents import cargar_pdfs
from utils.chunking import crear_chunks
from utils.embeddings import cargar_modelo_embeddings
from utils.store_vector import crear_vector_store


def agregar_metadatos_de_cita(chunks):
    """Agrega a cada chunk dos metadatos limpios para las citas:
    - documento: solo el nombre del archivo (sin la ruta 'docs\\...')
    - pagina: número de página como se ve en el visor de PDF (PyPDF cuenta desde 0)
    """
    for c in chunks:
        c.metadata["documento"] = os.path.basename(c.metadata.get("source", "desconocido"))
        c.metadata["pagina"] = c.metadata.get("page", 0) + 1
    return chunks


if __name__ == "__main__":
    print("=== 1. Carga de PDFs ===")
    documentos = cargar_pdfs("docs")

    print("\n=== 2. Chunking ===")
    chunks = crear_chunks(documentos)
    chunks = agregar_metadatos_de_cita(chunks)

    print("\n=== 3. Modelo de embeddings ===")
    embeddings = cargar_modelo_embeddings()

    print("\n=== 4. Indexación en ChromaDB ===")
    crear_vector_store(chunks, embeddings, reset=True)

    print("\nIngesta terminada. Ya puedes ejecutar el asistente.")