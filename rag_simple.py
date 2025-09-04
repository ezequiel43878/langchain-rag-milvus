from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.chat_models import init_chat_model
from langchain_milvus import Milvus

def load_pdf_documents(file_path: str):
    loader = PyPDFLoader(file_path)
    return loader.load()

def split_documents(docs, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    return splitter.split_documents(docs)

def setings_vector_store(embedding_model_name="models/gemini-embedding-001"):
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model_name)
    vector_store = Milvus(embedding_function=embeddings, collection_name="my_collection_test", connection_args={"host": "localhost", "port": "19530"})
    return vector_store

def create_vector_store(vector_store ,docs):
    ids = vector_store.add_documents(documents=docs)
    print(f"Document IDs in vector store: {ids}")

def build_llm_prompt(context: str, query: str) -> str:
    return (
        "Usa la siguiente información recuperada para responder la pregunta:\n"
        f"{context}\n\nPregunta: {query}\nRespuesta:"
    )

def query_llm(prompt: str, model_name="gemini-2.5-flash", provider="google_genai"):
    model = init_chat_model(model_name, model_provider=provider)
    return model.invoke(prompt)

def query_vector_store(vector_store, query: str, k=3):
    return vector_store.similarity_search_with_score(query, k=k)

def main():
    load_dotenv()
    file_path = "./nke-10k-2023-1-10.pdf"
    docs = load_pdf_documents(file_path)
    print(f"Total páginas cargadas: {len(docs)}")

    all_splits = split_documents(docs)
    print(f"Total fragmentos generados: {len(all_splits)}")

    vector_store = setings_vector_store()
    """ create_vector_store(vector_store, all_splits) """

    
    query = "Who are Nike's competitors?"
    results = query_vector_store(vector_store, query)
    
    if not results:
        print("No se encontraron documentos relevantes.")
        return

    retrieved_contents = [doc.page_content for doc, _ in results]
    context = "\n".join(retrieved_contents)
    llm_prompt = build_llm_prompt(context, query)

    llm_response = query_llm(llm_prompt)
    print("Respuesta del LLM:")
    print(llm_response)

if __name__ == "__main__":
    main()