import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

EMBED_MODEL = os.getenv("EMBEDDING_MODEL")

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

# Get embedding of the text using EMBED_MODEL
def get_embedding(text:str):
    respone = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )

    return respone.data[0].embedding


chunks = {
    "c0":"Leave Policy - Maternity Leave\nMaternity leave is 26 weeks of paid leave for the first two children." ,
    "c1":"Medical Policy - Maternity Cover\nHospitalization for childbirth is covered up to 75,000 rupees." ,
    "c2":"Travel Expense - Reimbursement\nSubmit expense claims within 30 days of the trip. Approved claims are reimbursed within 7 working days." ,
    "c3":"Tech Docs - Deployment Windows\nProduction deployments are allowed on Tuesdays and Thursdays between 11 AM and 4 PM." ,
}

ids = list(chunks.keys())
documents = list(chunks.values())

embeddings = []
for doc in documents:
    embedding = get_embedding(doc)
    embeddings.append(embedding)

# Chroma db :
chroma = chromadb.PersistentClient("./chromadbStorage")

zorvex_collection = chroma.get_or_create_collection(
    name="zorvex_technology",
    configuration={
        "hnsw":{
            "space": "cosine",
        }
    }
)

zorvex_collection.upsert( #It will update if an id is existing, otherwise it will insert a new record
   ids= ids,
   documents= documents,
   embeddings=embeddings
)


query_text = "how many paid leaves do we have?"
query_embedding = get_embedding(query_text)

result = zorvex_collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

print(result["documents"])