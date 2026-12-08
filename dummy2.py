import chromadb

client = chromadb.PersistentClient(
    path="./saved_embeddings"
)

collections = client.list_collections()

for collection in collections:
    print(collection.name)

collection = client.get_collection("rag_demo2")

print("Collection:", collection.name)
print("Total records:", collection.count())

