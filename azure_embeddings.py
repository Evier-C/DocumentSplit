import os
from openai import AzureOpenAI
from azure.core.credentials import AzureKeyCredential
endpoint = "https://east-docetl.cognitiveservices.azure.com/"
model_name = "text-embedding-3-small"
deployment = "text-embedding-3-small-2"
api_version = "2024-02-01"
with open("/Users/evier/Documents/embedding_key.txt", "r") as f:
    api_key = f.read().strip()
client = AzureOpenAI(
    api_version="2024-12-01-preview",
    endpoint=endpoint,
    credential=AzureKeyCredential(api_key)
)
response = client.embeddings.create(
    input=["first phrase","second phrase","third phrase"],
    model=deployment
)
for item in response.data:
    length = len(item.embedding)
    print(
        f'data[{item.index}]: length={length}, '
        f'[{item.embedding[0]}, {item.embedding[1]}, '
        f'..., {item.embedding[length-2]}, {item.embedding[length-1]}]'
    )
print(response.usage)