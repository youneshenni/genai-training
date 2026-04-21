from langchain.chat_models import init_chat_model
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
import questionary


import anthropic
from google import genai
from openai import OpenAI
from rich.prompt import Prompt
from rich.console import Console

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

    # Executes the three agent supervisor chain
    # which allows the user to interact with multiple
    # models in a single conversation. The answers are
    # then sent to the fourth model, which is the supervisor,
    # to determine which answer is the best one.
    # @param memory: The conversation history between the user and the models.
    # @param models: The list of models to interact with.
    def buildSupervisorChain(models):
        # Step 1: RunnableParallel - invoke all models concurrently
        parallel_models = RunnableParallel({
            f"model_{i}": model for i, model in enumerate(models)
        })
        # Step 2: RunnableLambda - collect responses and build supervisor prompt
        def build_supervisor_input(responses):
            for key, response in responses.items():
                console.print(f"Response from {key}:", style="bold blue")
                console.print(response.content, style="italic")

            supervisor_prompt = "You are a helpful assistant that compares the following answers and determines which one is the best. Here are the answers:\n\n"
            for i, (key, response) in enumerate(responses.items()):
                supervisor_prompt += f"Answer {i+1}:\n{response.content}\n\n"
            supervisor_prompt += "Please provide the best answer and explain why you chose it."

            console.print("Getting response from supervisor model...", style="bold yellow")
            return [SystemMessage(content=supervisor_prompt)] + memory

        # Step 3: Supervisor model evaluates the responses
        supervisor_model = init_chat_model("gpt-4")

        # Chain: parallel models -> build supervisor input -> supervisor model
        chain = parallel_models | RunnableLambda(build_supervisor_input) | supervisor_model

        return chain

    while True:
            prompt = Prompt.ask("Enter your question")
            memory.append(HumanMessage(content=prompt))
            selectedModels = questionary.checkbox("Select models", choices=allModels).ask()
            selectedModels = ['google_genai:' + model.split('/')[-1] if model in geminiModels else model for model in selectedModels]
            print(selectedModels)
            models = [init_chat_model(model) for model in selectedModels]
            chain = buildSupervisorChain(models)
            response = chain.invoke(memory)
            console.print("Supervisor response:", style="bold green")
            console.print(response.content, style="italic")
            memory.append(AIMessage(content=response.content))
except KeyboardInterrupt:
    console.print("\nGoodbye! 👋", style="bold green")





