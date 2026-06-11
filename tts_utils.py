import aiohttp
import asyncio
import logging
from src.core.base_client import AIClient

class OpenAIClient(AIClient):
    def __init__(self, api_key, model, base_url=None):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url or "https://api.openai.com/v1"
        self.timeout = aiohttp.ClientTimeout(total=30)

    async def check_health(self):
        """
        Verifies the OpenAI endpoint is reachable.
        For OpenAI, we just check if the base URL returns something reasonable or if we can list models.
        """
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                # We use /models as a lightweight health check
                async with session.get(f"{self.base_url}/models", headers=headers) as response:
                    if response.status == 200:
                        return True
                    else:
                        error_text = await response.text()
                        logging.error(f"OpenAI health check failed ({response.status}): {error_text}")
                        return False
        except Exception as e:
            logging.error(f"OpenAI health check failed: {e}")
            return False

    async def chat(self, messages, retries=3, backoff_factor=1.5):
        """
        Sends a chat request to OpenAI-compatible API with retries and exponential backoff.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        last_exception = None
        for attempt in range(retries):
            try:
                async with aiohttp.ClientSession(timeout=self.timeout) as session:
                    async with session.post(f"{self.base_url}/chat/completions", json=payload, headers=headers) as response:
                        if response.status == 200:
                            result = await response.json()
                            return result['choices'][0]['message']['content']
                        else:
                            error_text = await response.text()
                            logging.error(f"OpenAI API error ({response.status}): {error_text}")
                            raise Exception(f"OpenAI API error: {response.status}")
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                last_exception = e
                wait_time = backoff_factor ** attempt
                logging.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {wait_time:.2f}s...")
                await asyncio.sleep(wait_time)
            except Exception as e:
                logging.error(f"Unexpected error during OpenAI API call: {e}")
                raise e

        logging.error(f"All {retries} attempts failed.")
        raise last_exception
