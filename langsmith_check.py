from dotenv import load_dotenv

load_dotenv(override=True)

from langsmith import Client, traceable

client = Client()

@traceable(name="Connection Test", client=client)
def test_connection():
    return "Hello LangSmith!"

print(test_connection())

client.flush()
