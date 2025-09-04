from langchain.chat_models import init_chat_model

from dotenv import load_dotenv

load_dotenv()

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

message = "Write a poem about a lonely computer."

response = model.invoke(message)

print(response)

