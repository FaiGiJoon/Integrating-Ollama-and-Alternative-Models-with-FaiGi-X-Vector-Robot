import logging
from src.core.ollama_client import OllamaClient
from src.core.openai_client import OpenAIClient

class AIClientFactory:
    @staticmethod
    def get_client(config):
        """
        Returns an instance of the AI client based on the configuration.
        """
        provider = config.get("AI_PROVIDER", "ollama").lower()

        if provider == "ollama":
            logging.info(f"Using Ollama provider with model: {config['OLLAMA_MODEL']}")
            return OllamaClient(
                base_url=config["OLLAMA_BASE_URL"],
                model=config["OLLAMA_MODEL"]
            )
        elif provider == "openai":
            logging.info(f"Using OpenAI-compatible provider with model: {config['OPENAI_MODEL']}")
            return OpenAIClient(
                api_key=config["OPENAI_API_KEY"],
                model=config["OPENAI_MODEL"],
                base_url=config.get("OPENAI_BASE_URL")
            )
        else:
            raise ValueError(f"Unsupported AI provider: {provider}")
