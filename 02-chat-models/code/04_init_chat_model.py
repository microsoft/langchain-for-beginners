"""
Provider-Agnostic Model Initialization
Run: python 02-chat-models/code/04_init_chat_model.py

This example uses init_chat_model() with a Microsoft Foundry deployment.
Set AI_ENDPOINT to the OpenAI v1 endpoint, such as
https://your-resource.openai.azure.com/openai/v1, and AI_MODEL to your deployment name.

🤖 Try asking GitHub Copilot Chat (https://github.com/features/copilot):
- "What are the advantages of init_chat_model over using ChatOpenAI directly?"
- "How would I switch from Azure AI to Anthropic using init_chat_model?"
"""

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

# Load environment variables
load_dotenv()


def azure_ai_example():
    """Demonstrate init_chat_model() with LangChain Azure AI."""
    print("\n=== init_chat_model() with Azure AI ===\n")

    endpoint = os.getenv("AI_ENDPOINT")
    api_key = os.getenv("AI_API_KEY")
    if not endpoint or not api_key:
        raise ValueError("Set AI_ENDPOINT and AI_API_KEY for your Foundry deployment.")

    model_name = os.getenv("AI_MODEL", "gpt-5-mini")

    print(f"🔗 Using endpoint: {endpoint}")
    print(f"🤖 Using model: {model_name}\n")

    # Initialize model using the azure_ai provider prefix
    # Format: "azure_ai:<model_name>"
    model = init_chat_model(
        f"azure_ai:{model_name}", endpoint=endpoint, credential=api_key
    )

    response = model.invoke([
        HumanMessage(content="What is LangChain in one sentence?")
    ])

    print("✅ Response:", response.content)


def switching_providers_concept():
    """Show provider-specific initialization and the shared invocation."""
    print("\n=== Provider Switching Concepts ===\n")
    print("Choose one initialization for your provider:\n")
    print("  # Foundry: use the deployment name, endpoint and key from Option 2")
    print('  model = init_chat_model(f"azure_ai:{model_name}", endpoint=endpoint, credential=api_key)')
    print()
    print("  # OpenAI: set OPENAI_API_KEY for your OpenAI account")
    print('  model = init_chat_model("openai:gpt-5-mini")')
    print()
    print("  # With either model")
    print('  response = model.invoke("What is LangChain?")')


def main():
    print("🔌 Provider-Agnostic Initialization with LangChain Azure AI\n")
    print("=" * 60)

    try:
        azure_ai_example()
        switching_providers_concept()

        print("\n" + "=" * 60)
        print("\n📚 Key Takeaways:")
        print("  - Use 'azure_ai:<deployment_name>' for Microsoft Foundry")
        print("  - Pass AI_ENDPOINT and AI_API_KEY as endpoint and credential")
        print("  - init_chat_model() provides a unified interface across providers")
        print()
    except ImportError as error:
        print(f"⚠️  Missing dependency: {error}")
        print("\n💡 Install LangChain Azure AI with:")
        print("   pip install langchain-azure-ai")
    except Exception as error:
        print(f"❌ Error: {error}")
        print("\n💡 Make sure your .env file has:")
        print("   - AI_ENDPOINT set to https://your-resource.openai.azure.com/openai/v1")
        print("   - AI_API_KEY set to your Foundry resource key")
        print("   - AI_MODEL set to your deployment name")


if __name__ == "__main__":
    main()
