from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_chroma import Chroma
from models import Models
import time
import psutil
import GPUtil

# Monitorar consumo de recursos
def monitor_resources(response_time, llm):
    memory_usage = psutil.virtual_memory().percent
    cpu_usage = psutil.cpu_percent(interval=0.1)
    gpu_usage = GPUtil.getGPUs()[0].load
    print(f"Modelo usado: {llm.model}")
    print(f"Parâmetro k: {config['k']}")
    print(f"chunk_size: 300")
    print(f"Tempo de resposta: {response_time:.2f} segundos")
    print(f"Uso de memória: {memory_usage}%")
    print(f"Uso de CPU: {cpu_usage}%")
    print(f"Uso de GPU: {gpu_usage*100}%\n\n")


# Configs Parâmetro k
config = {
    "collection_name": "documents",
    "k": 5,  # Número de documentos mais relevantes retornados
    "persist_directory": "./db/chroma_langchain_db",
}

# Inicializar os modelos
models = Models()
embeddings = models.embeddings_ollama
llm = models.model_ollama
#llm = models.model_deepseek

# Inicializar o vetor store (DB)
vector_store = Chroma(
    collection_name=config["collection_name"],
    embedding_function=embeddings,
    persist_directory=config["persist_directory"],
)

# Definir o prompt
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Você é um assistente útil e deve sempre responder em português. Não inclua reflexões internas ou tags como <think>. Use apenas o contexto fornecido."),

        ("human", "Use a pergunta do usuáio {input} para responder. Use apenas o {context} para responder a pergunta.")
    ]
)

# Configurar a chain de recuperação
retriever = vector_store.as_retriever(kwargs={"k": config["k"]})
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

def exibir_prompt_manual(query, context_docs):
    print("\n" + "="*80)
    print("Prompt manual para colar no ChatGPT:")
    print("="*80)
    print("Use apenas o seguinte contexto para responder à pergunta:\n")

    for i, doc in enumerate(context_docs, 1):
        print(f"{i}. {doc.page_content.strip()}\n")

    print(f"Pergunta: {query}")
    print("="*80 + "\n")
    
# Loop principal
def main():
    while True:
        query = input("Usuário (ou digite 'q' para sair): ")
        if query.lower() in ['q']:
            break

        start_time = time.time()
        
        # Recuperar documentos primeiro
        docs = retriever.invoke(query)
        # Exibir prompt manual antes da resposta automática
        # exibir_prompt_manual(query, docs)
        
        result = retrieval_chain.invoke({"input": query})
        end_time = time.time()

        response_time = end_time - start_time
        monitor_resources(response_time, llm)
        print("\n\nAssistente: ", result["answer"])

# Executar o loop principal
if __name__ == "__main__":
    main()
