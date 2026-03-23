from utils.documentation_retriever_utils import ProductDocumentationRetriever
from langchain_classic.chains import LLMChain
from langchain_classic.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

class ProductDocumentationExplainer:
    def __init__(self, collection_name: str, model_name_factual="gpt-4o-mini", model_name_simplify="gpt-4o-mini"):
        # Initialize retriever
        self.retriever = ProductDocumentationRetriever(collection_name)
        
        # Initialize factual chain
        factual_prompt = ChatPromptTemplate.from_template("""
        You are a technical assistant for field mechanics. Answer the following question FACTUALLY using ONLY the provided documents. 
        Try to make your answers short and concise.
        Do NOT simplify or make it friendly yet.

        Question: {query}

        Documents:
        {documents}

        Answer:
        """)
        self.factual_chain = LLMChain(
            llm=ChatOpenAI(model_name=model_name_factual, temperature=0),
            prompt=factual_prompt
        )

        # Initialize simplify chain
        simplify_prompt = ChatPromptTemplate.from_template("""
        You are a technical documentation explainer for field mechanics. Rewrite the following text in clear, practical, technician-facing language.
        Keep all facts correct, remove unnecessary jargon, and structure it for easy understanding in the field. 
        Mention the source document(s) in your answer if possible.

        Document Name: {document_name}
        Source: {source}
        Text:
        {factual_answer}
        """)
        self.simplify_chain = LLMChain(
            llm=ChatOpenAI(model_name=model_name_simplify, temperature=0.1),
            prompt=simplify_prompt)

    @staticmethod
    def format_docs_with_source(docs):
        formatted_docs = []
        for doc in docs:
            source = doc['metadata'].get("source", "Unknown source")
            content = doc['content']
            formatted_docs.append(f"Source: {source}\nContent:\n{content}")
        return "\n\n".join(formatted_docs)

    def explain_documentation(self, query: str, history=None) -> str:
        docs = self.retriever.get_docs(query)
        
        combined_docs = self.format_docs_with_source(docs)

        # Step 1: generate factual answer
        factual_answer = self.factual_chain.invoke({"query": query, "documents": combined_docs})["text"]

        # Step 2: include history in simplification prompt if available
        if history:
            # Prepend conversation history to factual answer for context
            history_text = "\n".join([f"{h['role'].capitalize()}: {h['content']}" for h in history])
            factual_answer = f"{history_text}\nPrevious context:\n{factual_answer}"

        # Step 3: simplify the factual answer
        document_name = None
        source = None
        if len(docs) > 0:
            print(docs)
            document_name = docs[0]['metadata'].get("document_name") or docs[0]['metadata'].get("title") or "Unknown Document"
            source = ", ".join([doc['metadata'].get("source", "Unknown source") for doc in docs])

        simplified_answer = self.simplify_chain.invoke({
            "document_name": document_name,
            "factual_answer": factual_answer,
            "source": source
        })["text"]
        
        return simplified_answer

def build_contextual_query(query, history):
    if not history:
        return query
    # Take last user question + bot answer
    last_turns = history[-2:]  # last user + bot
    context = " ".join([turn['content'] for turn in last_turns])
    return f"{context} {query}"