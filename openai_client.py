from abc import ABC, abstractmethod

class AIClient(ABC):
    @abstractmethod
    async def check_health(self):
        """
        Verifies the AI service is active and reachable.
        """
        pass

    @abstractmethod
    async def chat(self, messages, retries=3, backoff_factor=1.5):
        """
        Sends a chat request to the AI service.
        """
        pass
