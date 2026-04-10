from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
import chromadb
from PIL import Image
from sentence_transformers import SentenceTransformer
from fastapi.staticfiles import StaticFiles
import io

app = FastAPI()
app.mount("/furniture-images", StaticFiles(directory="furniture-images"), name="furniture-images")

# 1. 노트북 설정과 동일하게 로드
model = SentenceTransformer('facebook/dino-vits16')
client = chromadb.PersistentClient(path="./chroma_db")
print(client.list_collections())
collection = client.get_collection(name="furniture")

@app.get("/", response_class=HTMLResponse)
async def main():
    return open("index.html", encoding="utf-8").read()

@app.post("/search")
async def search(file: UploadFile = File(...)):
    # 이미지 읽기 및 벡터화
    image = Image.open(io.BytesIO(await file.read()))
    query_vector = model.encode(image).tolist()
    
    # 가장 가까운 데이터 3개 검색
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=3
    )
    
    # 결과 가공
    matches = []
    for i in range(len(results['ids'][0])):
        matches.append({
            "name": results['metadatas'][0][i].get('name', '알 수 없음'),
            "score": round(results['distances'][0][i], 4),
            "image": results['metadatas'][0][i].get('uri', '') # 저장된 이미지 경로
        })
    
    return {"matches": matches}