from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
import uvicorn
import os
from datetime import datetime
import aiofiles
import traceback
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

UPLOAD_DIRECTORY = "./optical_result/0000001"  

def generate_frame_filename(index, file_extension):

    return f"frame_{index:05d}{file_extension}"

@app.post("/returnpicture/")
async def upload_image(file: UploadFile = File(...)):
    try:
        
        os.makedirs(UPLOAD_DIRECTORY, exist_ok=True)
        
        
        file_extension = os.path.splitext(file.filename)[1]
        
       
        index = len([name for name in os.listdir(UPLOAD_DIRECTORY) if os.path.isfile(os.path.join(UPLOAD_DIRECTORY, name))])
        
     
        new_filename = generate_frame_filename(index, file_extension)
        
      
        file_path = os.path.join(UPLOAD_DIRECTORY, new_filename)
        
 
        async with aiofiles.open(file_path, "wb") as buffer:
            content = await file.read()
            await buffer.write(content)
        
        return JSONResponse(content={
            "filename": new_filename,
            "message": "Image uploaded successfully",
            "file_path": file_path
        }, status_code=200)
    
    except Exception as e:
        logger.error("An error occurred while uploading the image:", exc_info=True)
        return JSONResponse(content={
            "message": f"Failed to upload image. Error: {str(e)}"
        }, status_code=500)

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    logger.error(f"HTTP exception: {exc.detail}", exc_info=True)
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": str(exc.detail)}
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.error("Request validation error:", exc_info=True)
    error_details = exc.errors()
    logger.error(f"Validation error details: {error_details}")
    return JSONResponse(
        status_code=422,
        content={"message": "Invalid request", "details": error_details}
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("An unexpected error occurred:", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"message": "An unexpected error occurred", "details": str(exc)}
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8200)