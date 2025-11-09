# chatbot.py

# chatbot.py

import os
from dotenv import load_dotenv
import streamlit as st
from qdrant_client import QdrantClient

# Load environment variables
load_dotenv()

# Correct imports for LangChain 1.x (core + community + classic)
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Qdrant
from langchain_community.chat_models import ChatOllama




class ChatbotManager:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en",
        device: str = "cpu",
        encode_kwargs: dict = {"normalize_embeddings": True},
        llm_model: str = "llama3.2:3b",
        llm_temperature: float = 0.7,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "vector_db",
    ):
        """Initializes embeddings, LLM, and Qdrant connection."""
        self.model_name = model_name
        self.device = device
        self.encode_kwargs = encode_kwargs
        self.llm_model = llm_model
        self.llm_temperature = llm_temperature
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name

        # Initialize embeddings
        self.embeddings = HuggingFaceBgeEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs=self.encode_kwargs,
        )

        # Initialize local LLM
        self.llm = ChatOllama(
            model=self.llm_model,
            temperature=self.llm_temperature,
        )

        # Define prompt template
        self.prompt_template = """Use the following pieces of information to answer the user's question.
If you don't know the answer, just say you don't know — don't try to make it up.

Context: {context}
Question: {question}

Helpful answer:
"""

        # Connect to Qdrant
        self.client = QdrantClient(url=self.qdrant_url, prefer_grpc=False)
        self.db = Qdrant(
            client=self.client,
            embeddings=self.embeddings,
            collection_name=self.collection_name
        )

        # Initialize retriever and prompt
        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "question"]
        )
        self.retriever = self.db.as_retriever(search_kwargs={"k": 1})
        self.chain_type_kwargs = {"prompt": self.prompt}

        # Initialize RetrievalQA chain
        self.qa = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=False,
            chain_type_kwargs=self.chain_type_kwargs,
            verbose=False
        )

    def get_response(self, query: str) -> str:
        """Return model response for a given query."""
        try:
            return self.qa.run(query)
        except Exception as e:
            st.error(f"⚠️ Error while processing your request: {e}")
            return "⚠️ Sorry, something went wrong."
