from langchain import chat_models
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import questionary

load_dotenv()


import anthropic
from google import genai
from openai import OpenAI
from rich.prompt import Prompt
from rich.console import Console
from dotenv import load_dotenv

try:
    load_dotenv()

    claudeClient = anthropic.Anthropic()
    claudeModels = list(map(lambda model: model.id, claudeClient.models.list().data))
    geminiClient = genai.Client()
    geminiModels = list(map(lambda model: model.name, geminiClient.models.list().page))
    openAiClient = OpenAI()
    openAiModels = list(map(lambda model: model.id, openAiClient.models.list().data))

    allModels = claudeModels[:3] + geminiModels[:3] + openAiModels[:3]
    console = Console()

    memory = []

    while True:
            prompt = Prompt.ask("Enter your question")
            memory.append({"role": "user", "content": prompt})
            selectedModel = questionary.select("Select a model", choices=allModels).ask()
            model = init_chat_model(selectedModel)
            response = model.invoke(memory).content
            memory.append({"role": "assistant", "content": response})
            console.print(f"Response from {selectedModel}:", style="bold blue")
            console.print(response, style="italic")
except KeyboardInterrupt:
    console.print("\nGoodbye! 👋", style="bold green")





