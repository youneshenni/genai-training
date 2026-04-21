from rich.prompt import Prompt
from rich.console import Console

name = Prompt.ask("Enter your name")

console = Console()
console.print(f"Hello, {name}!", style="bold green")
