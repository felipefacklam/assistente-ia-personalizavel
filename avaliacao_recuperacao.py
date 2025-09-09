from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_chroma import Chroma
from models import Models
import time
import psutil
import GPUtil

# Parâmetros de avaliação
config = {
    "collection_name": "documents",
    "k": 5,
    "persist_directory": "./db/chroma_langchain_db",
}

# Inicializar os modelos
models = Models()
embeddings = models.embeddings_ollama
llm = models.model_ollama  # ou models.model_deepseek

# Banco vetorial
vector_store = Chroma(
    collection_name=config["collection_name"],
    embedding_function=embeddings,
    persist_directory=config["persist_directory"],
)

# Recuperador
retriever = vector_store.as_retriever(search_kwargs={"k": config["k"]})

# Funções de avaliação
def calcular_recall_mrr(retrieved_ids, expected_ids):
    recall = len(set(retrieved_ids) & set(expected_ids)) / len(expected_ids)
    mrr = 0
    for i, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in expected_ids:
            mrr = 1 / i
            break
    return recall, mrr

# Gold standard com base nos trechos esperados (ajuste os IDs reais após ingestão)
gold_standard = {
    "Qual é a carga horária total do curso de TSI do IFSul?": {"trecho1_id"},
    "Qual é o título que o aluno recebe ao concluir o curso?": {"trecho2_id"},
    "Qual é a missão do IFSul segundo o PPC?": {"trecho3_id"},
    "Como é organizada a matrícula nos cursos do IFSul?": {"trecho4_id"},
    "Quais são os valores do IFSul conforme o PPC?": {"trecho5_id"},
}

# Perguntas para teste
test_questions = list(gold_standard.keys())

# Rodar avaliação
def rodar_avaliacao():
    print("\n==== INICIANDO AVALIAÇÃO ====\n")
    resultados = []

    for pergunta in test_questions:
        expected_ids = gold_standard[pergunta]

        # Recuperar documentos
        docs = retriever.invoke(pergunta)
        retrieved_ids = [doc.metadata.get("id", "") for doc in docs]

        recall, mrr = calcular_recall_mrr(retrieved_ids, expected_ids)

        resultados.append({
            "pergunta": pergunta,
            "recall@k": round(recall, 2),
            "mrr": round(mrr, 2)
        })

    # Exibir resultados
    print(f"\n{'Pergunta':<60} | Recall@k | MRR")
    print("-" * 80)
    for r in resultados:
        print(f"{r['pergunta']:<60} | {r['recall@k']:^9} | {r['mrr']:^5}")
    print("\n==== AVALIAÇÃO FINALIZADA ====\n")

# Rodar se chamado diretamente
if __name__ == "__main__":
    rodar_avaliacao()
