import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from uuid import uuid4
from models import Models
import psutil
import GPUtil

# Monitorar consumo de recursos
def monitor_resources(start_time, end_time):
    memory_usage = psutil.virtual_memory().percent
    cpu_usage = psutil.cpu_percent(interval=0.1)
    gpu_usage = GPUtil.getGPUs()[0].load
    print(f"Tempo de ingestão: {end_time - start_time:.2f} segundos")
    print(f"Uso de memória: {memory_usage}%")
    print(f"Uso de CPU: {cpu_usage}%")
    print(f"Uso de GPU: {gpu_usage*100}%\n\n")

# Config Parâmetros
config = {
    "data_folder": "./data",
    "chunk_size": 500,
    "chunk_overlap": 50,
    "check_interval": 10,
}

# Inicializar os modelos
models = Models()
embeddings = models.embeddings_ollama
llm = models.model_ollama

# Chroma vector store
vector_store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory="./db/chroma_langchain_db",
)

# Ingestão de um arquivo
def ingest_file(file_path, chunk_size, chunk_overlap):
    if not file_path.lower().endswith('.pdf'):
        print(f"Skipping non-PDF file: {file_path}")
        return

    print(f"Ingerindo arquivo(s)...")
    start_time = time.time()
    
    loader = PyPDFLoader(file_path)
    loaded_documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n", " ", ""]
    )
    documents = text_splitter.split_documents(loaded_documents)
    uuids = [str(uuid4()) for _ in range(len(documents))]
    vector_store.add_documents(documents=documents, ids=uuids)

    for i, doc in enumerate(documents):
        print(f"{i}: {uuids[i]}")
        print(doc.page_content[:200])
        print("="*50)
    
    end_time = time.time()
    print(f"\n\nArquivo ingerido: {file_path}")
    print(f"Documentos processados: {len(documents)}")
    monitor_resources(start_time, end_time)
    

# Loop principal
def main_loop(config):
    while True:
        for filename in os.listdir(config["data_folder"]):
            if not filename.startswith("_"):
                file_path = os.path.join(config["data_folder"], filename)
                ingest_file(
                    file_path,
                    chunk_size=config["chunk_size"],
                    chunk_overlap=config["chunk_overlap"]
                )
                new_filename = "_" + filename
                new_file_path = os.path.join(config["data_folder"], new_filename)
                os.rename(file_path, new_file_path)
        time.sleep(config["check_interval"])

# Executar o loop principal
if __name__ == "__main__":
    print(f"Configuração: {config}")
    main_loop(config)
