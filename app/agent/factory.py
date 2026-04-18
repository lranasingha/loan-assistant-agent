"""
Model Factory — Abstracts LLM and Embedding providers.

This allows us to seamlessly swap between local Ollama during development
and AWS Bedrock in production just by changing the .env configuration.
"""

import logging
import os
from dotenv import load_dotenv

from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()
logger = logging.getLogger(__name__)


def create_llm_integration(temperature: float = 0.0):
    """Factory method to get the ChatModel based on configuration."""
    model_provider = os.getenv("MODEL_PROVIDER", "ollama").lower()
    
    if model_provider == "ollama":
        logger.info("Factory: Creating Ollama LLM")
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )
        
    elif model_provider == "bedrock":
        try:
            from langchain_aws import ChatBedrock
        except ImportError:
            raise ImportError("Please install `langchain-aws boto3` to use AWS Bedrock.")
            
        logger.info("Factory: Creating AWS Bedrock LLM")
        return ChatBedrock(
            model_id=os.getenv("BEDROCK_MODEL", "anthropic.claude-3-5-sonnet-20241001-v1:0"),
            region_name=os.getenv("AWS_REGION", "us-east-1"),
            model_kwargs={"temperature": temperature},
        )
        
    else:
        raise ValueError(f"Unsupported model provider: {model_provider}")


def create_embeddings_integration():
    """Factory method to get the Embeddings model based on configuration."""
    model_provider = os.getenv("MODEL_PROVIDER", "ollama").lower()
    
    if model_provider == "ollama":
        logger.info("Factory: Creating Ollama Embeddings")
        return OllamaEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
        
    elif model_provider == "bedrock":
        try:
            from langchain_aws import BedrockEmbeddings
        except ImportError:
            raise ImportError("Please install `langchain-aws boto3` to use AWS Bedrock.")
            
        logger.info("Factory: Creating AWS Bedrock Embeddings")
        return BedrockEmbeddings(
            model_id=os.getenv("BEDROCK_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"),
            region_name=os.getenv("AWS_REGION", "us-east-1"),
        )
        
    else:
        raise ValueError(f"Unsupported model provider: {model_provider}")