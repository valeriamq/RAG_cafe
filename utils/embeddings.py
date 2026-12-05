from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from transformers.utils import logging as hf_logging
import os
import numpy as np
import torch

# Ocultar la barra "Loading weights" y los avisos de transformers
hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()

load_dotenv()

# Qwen3-Embedding es multilingüe: nuestros PDFs están en español.
# (BAAI/bge-base-en-v1.5, el de clase, está entrenado solo en inglés)
MODELO_EMBEDDINGS = os.getenv("EMBEDDINGS_MODEL", "Qwen/Qwen3-Embedding-0.6B")


def cargar_modelo_embeddings(model_name=None, device="cpu"):
    """Carga un modelo de embeddings de Hugging Face a través de LangChain.

    Args:
        model_name: nombre del modelo en Hugging Face.
        device: "cpu" o "cuda" si hay GPU disponible.

    Returns:
        Objeto HuggingFaceEmbeddings con los métodos embed_documents y embed_query.
    """
    return HuggingFaceEmbeddings(
        model_name=model_name or MODELO_EMBEDDINGS,
        # float32: precisión completa. Sin esto el modelo carga en bfloat16,
        # que en CPU altera los puntajes de similitud.
        model_kwargs={"device": device, "model_kwargs": {"dtype": torch.float32}},
        encode_kwargs={"normalize_embeddings": True},
        # Qwen3 recupera mejor si la PREGUNTA lleva su instrucción "query".
        # Los fragmentos (documentos) se codifican sin instrucción.
        query_encode_kwargs={"normalize_embeddings": True, "prompt_name": "query"},
    )


if __name__ == "__main__":
    model = cargar_modelo_embeddings()

    preguntas = [
        "¿Cuál es la humedad máxima permitida para exportar café?",   # directa
        "¿Cuánta agua puede tener el grano de café para exportarlo?",  # parafraseada
    ]
    fragmentos = [
        "Humedad: no debe sobrepasar del doce punto cinco por ciento (12,5%).",
        "Cinco granos mordidos o cortados equivalen a una falta.",
        "La catación evalúa aroma, acidez, cuerpo y sabor de la bebida.",
    ]

    v_fragmentos = np.array(model.embed_documents(fragmentos))
    print(f"Dimensión de cada vector: {v_fragmentos.shape[1]}")

    for pregunta in preguntas:
        v_pregunta = np.array(model.embed_query(pregunta))
        print(f"\nPregunta: {pregunta}")
        for texto, score in zip(fragmentos, v_fragmentos @ v_pregunta):
            print(f"  {score:.4f}  {texto}")