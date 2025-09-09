from langchain_ollama import ChatOllama, OllamaEmbeddings

class Models:
    def __init__(self):
        # embedding do Ollama
        self.embeddings_ollama = OllamaEmbeddings(model="mxbai-embed-large")

        # modelo Llama via Ollama
        self.model_ollama = ChatOllama(
            model="llama3.2",
            temperature=0,
        )

        # modelo Deepseek via Ollama
        self.model_deepseek = ChatOllama(
            model="deepseek-r1:7b",
            temperature=0
        )
