from utils.load_documents import cargar_pdfs

documentos = cargar_pdfs(verbose=False)

# 1. Cuánto texto tiene una página típica de cada PDF
por_pdf = {}
for d in documentos:
    nombre = d.metadata["source"].replace("\\", "/").split("/")[-1]
    por_pdf.setdefault(nombre, []).append(len(d.page_content))

print("Caracteres por página:")
for nombre, largos in por_pdf.items():
    print(f"  {nombre}")
    print(f"     mín {min(largos)}, promedio {sum(largos)//len(largos)}, máx {max(largos)}")

# 2. Cómo sale el texto: una página de la resolución y una de un artículo
for indice in [85, 40]:
    d = documentos[indice]
    print("\n" + "=" * 70)
    print(f"{d.metadata['source']}  |  página {d.metadata['page'] + 1}")
    print("=" * 70)
    print(d.page_content[:1200])