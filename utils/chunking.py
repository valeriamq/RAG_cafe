from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.load_documents import cargar_pdfs

# Valores justificados en el informe (ver README, sección de ingesta)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def crear_chunks(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, verbose=True):
    """Divide una lista de Document en fragmentos (chunks) más pequeños.

    Args:
        documents: lista de Document (por ejemplo, la salida de cargar_pdfs).
        chunk_size: tamaño máximo de cada fragmento, en caracteres.
        chunk_overlap: caracteres compartidos entre fragmentos consecutivos.
        verbose: si es True, imprime estadísticas del chunking.

    Returns:
        Lista de Document, uno por fragmento, conservando los metadatos originales
        (source y page), que se usan después para citar documento y página.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\nARTÍCULO", "\n\n", "\n", ". ", " "],
        keep_separator="start",  # "ARTÍCULO" queda al inicio del fragmento, no al final del anterior
    )

    chunks = text_splitter.split_documents(documents)

    if verbose:
        print(f"Documentos originales (páginas): {len(documents)}")
        print(f"Fragmentos generados:            {len(chunks)}")
        if documents:
            print(f"Factor de expansión:             {len(chunks)/len(documents):.1f}x")

    return chunks


if __name__ == "__main__":
    documents = cargar_pdfs(verbose=False)
    chunks = crear_chunks(documents)

    # Fragmentos por documento
    conteo = {}
    for c in chunks:
        nombre = c.metadata["source"].replace("\\", "/").split("/")[-1]
        conteo[nombre] = conteo.get(nombre, 0) + 1
    print("\nFragmentos por documento:")
    for nombre, n in conteo.items():
        print(f"  {n:4d}  {nombre}")

    # Ejemplo: el fragmento que contiene el requisito de humedad de la resolución
    for c in chunks:
        if "3.1. Humedad" in c.page_content:
            print("\nEjemplo — fragmento con el requisito de humedad:")
            print(f"  Fuente:   {c.metadata['source']}")
            print(f"  Página:   {c.metadata['page'] + 1}")
            print(f"  Longitud: {len(c.page_content)} caracteres")
            print("-" * 60)
            print(c.page_content)
            break