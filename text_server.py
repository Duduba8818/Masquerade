from fastapi import FastAPI
from pydantic import BaseModel
from model import GPT2PPL
import time

app = FastAPI()


model = GPT2PPL()

class SentenceInput(BaseModel):
    sentence: str

@app.post("/process_sentence")
async def process_sentence(input_data: SentenceInput):
    sentence = input_data.sentence
    print("sen",sentence)
    
    start_time = time.time()
    result = model(sentence)
    end_time = time.time()
    
    processing_time = end_time - start_time
    
    return {
        "result": result,
        "processing_time": processing_time
    }

if __name__ == "__main__":
    model = GPT2PPL()
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8300)