# rag_simple.py

Este script implementa un flujo básico de RAG (Retrieval-Augmented Generation) usando LangChain y Milvus como vector store.

## ¿Qué hace?

1. **Carga un PDF** usando `PyPDFLoader`.
2. **Divide el texto** en fragmentos con `RecursiveCharacterTextSplitter`.
3. **Genera embeddings** con Google Gemini.
4. **(Opcional) Inserta los fragmentos en Milvus** como vectores.
5. **Realiza una búsqueda semántica** en Milvus usando una consulta.
6. **Construye un prompt** con los fragmentos recuperados y la consulta.
7. **Envía el prompt a un modelo LLM** (Gemini) y muestra la respuesta.

## Uso

1. Configura las variables de entorno necesarias (API keys, etc).
2. Asegúrate de tener Milvus corriendo en `localhost:19530`.
3. Coloca tu PDF en la ruta indicada (`./nke-10k-2023-1-10.pdf`).
4. Ejecuta el script:

   ```bash
   python3 -m venv .venv
   pip install -r requirement.txt
   python rag_simple.py
   ```

5. (Opcional) Descomenta la línea `create_vector_store(vector_store, all_splits)` para agregar los vectores a Milvus.

## Notas

- Cada vez que agregas documentos a Milvus, se insertan nuevos vectores, incluso si son los mismos documentos.
- Se recomienda usar una colección por agente y distinguir documentos usando metadatos.
- El script está preparado para consultas semánticas y generación de respuestas con LLM.
