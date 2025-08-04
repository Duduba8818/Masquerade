import sys
import argparse
import os
import cv2
import numpy as np
import torch
from PIL import Image
import torch.nn
import torchvision.transforms as transforms
from tqdm import tqdm
import traceback
import aiohttp
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn
from datetime import datetime
import aiofiles
import asyncio

sys.path.append('core')
from raft import RAFT  # Assuming RAFT is your model defined in the core module
from utils import flow_viz
from utils.utils import InputPadder
from natsort import natsorted

app = FastAPI()

UPLOAD_DIRECTORY = "./uploadsave"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 4  # Adjust based on your GPU memory

@app.post("/upload_video_stream/")
async def upload_video_stream(request: Request):
    try:
        os.makedirs(UPLOAD_DIRECTORY, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_filename = f"uploaded_video_{timestamp}.mp4"
        file_path = os.path.join(UPLOAD_DIRECTORY, new_filename)
        
        async with aiofiles.open(file_path, "wb") as buffer:
            async for chunk in request.stream():
                await buffer.write(chunk)

        args = parse_arguments(file_path)
        await process_video(args)
        
        # Clear GPU memory after processing
        clear_gpu_memory()
        
        return JSONResponse(content={
            "filename": new_filename,
            "message": "Video uploaded and processed successfully"
        }, status_code=200)
    
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(content={
            "message": f"Failed to upload or process video. Error: {str(e)}"
        }, status_code=500)

def parse_arguments(file_path):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default="raft_model/raft-things.pth")
    parser.add_argument('--path', default=file_path)
    parser.add_argument('--folder_original_path', default="frame/000009")
    parser.add_argument('--folder_optical_flow_path', default="optical_result/000009")
    parser.add_argument('--small', action='store_true')
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--alternate_corr', action='store_true')
    return parser.parse_args()

async def process_video(args):
    model = load_model(args)
    images = video_to_frames(args.path, args.folder_original_path)
    
    for i in tqdm(range(0, len(images) - 1, BATCH_SIZE)):
        batch_imgs1 = images[i:i+BATCH_SIZE]
        batch_imgs2 = images[i+1:i+BATCH_SIZE+1]
        
        if len(batch_imgs1) != len(batch_imgs2):
            # Handle the last incomplete batch
            batch_imgs2 = batch_imgs2 + [batch_imgs2[-1]]
        
        await process_batch(model, batch_imgs1, batch_imgs2, args.folder_optical_flow_path)

def load_model(args):
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model, map_location=DEVICE))
    model = model.module.to(DEVICE).eval()
    return model

def video_to_frames(video_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_filename = os.path.join(output_folder, f"frame_{len(frames):05d}.png")
        cv2.imwrite(frame_filename, frame)
        frames.append(frame_filename)
    
    cap.release()
    return natsorted(frames)

async def process_batch(model, batch_imgs1, batch_imgs2, folder_optical_flow_path):
    with torch.no_grad():
        batch1 = torch.cat([load_image(img) for img in batch_imgs1], dim=0)
        batch2 = torch.cat([load_image(img) for img in batch_imgs2], dim=0)
        
        padder = InputPadder(batch1.shape)
        batch1, batch2 = padder.pad(batch1, batch2)
        
        flow_low, flow_up = model(batch1, batch2, iters=20, test_mode=True)
        
        tasks = []
        for i, (img1, flo) in enumerate(zip(batch1, flow_up)):
            task = viz(img1, flo, folder_optical_flow_path, batch_imgs1[i])
            tasks.append(task)
        
        await asyncio.gather(*tasks)

def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)

async def viz(img, flo, folder_optical_flow_path, imfile1):
    flo = flo.permute(1,2,0).cpu().numpy()
    flo = flow_viz.flow_to_image(flo)
    
    content = os.path.basename(imfile1)
    output_path = os.path.join(folder_optical_flow_path, content)
    
    _, img_encoded = cv2.imencode('.png', flo)
    img_bytes = img_encoded.tobytes()
    
    try:
        # os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # async with aiofiles.open(output_path, 'wb') as f:
        #     await f.write(img_bytes)
        
        upload_url = "http://192.168.1.11:8200/returnpicture/"
        async with aiohttp.ClientSession() as session:
            data = aiohttp.FormData()
            data.add_field('file', img_bytes, filename='image.png', content_type='image/png')
            async with session.post(upload_url, data=data) as response:
                if response.status == 200:
                    print(f"Image uploaded successfully. Server response: {await response.text()}")
                else:
                    print(f"Failed to upload image. Status code: {response.status}")
    except Exception as e:
        print(f"Failed to process or upload image. Error: {e}")

def clear_gpu_memory():
    """Clears the GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

if __name__ == "__main__":
    try:
        uvicorn.run(app, host="0.0.0.0", port=8100)
    except Exception as e:
        print("An error occurred while starting the server:")
        traceback.print_exc()
        sys.exit(1)
