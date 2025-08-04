import sys
import argparse
import os
import cv2
import glob
import numpy as np
import torch
from PIL import Image
import pandas as pd
import torch
import torch.nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm
import traceback
import sys
import requests
sys.path.append('core')
from raft import RAFT
from utils import flow_viz
from utils.utils import InputPadder
from natsort import natsorted
from utils1.utils import get_network, str2bool, to_cuda
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score,roc_auc_score
import time
import fastapi
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn
import os
from datetime import datetime
import aiofiles
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI()

UPLOAD_DIRECTORY = "./uploadsave"

@app.post("/upload_video_stream/")
async def upload_video_stream(request: Request):
    try:
        # 确保上传目录存在
        os.makedirs(UPLOAD_DIRECTORY, exist_ok=True)
        
        # 生成唯一的文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_filename = f"uploaded_video_{timestamp}.mp4"
        
        # 构建完整的文件路径
        file_path = os.path.join(UPLOAD_DIRECTORY, new_filename)
        
        # 以异步方式接收和保存流式数据
        async with aiofiles.open(file_path, "wb") as buffer:
            async for chunk in request.stream():
                await buffer.write(chunk)

        parser = argparse.ArgumentParser()
        parser.add_argument('--model', help="restore checkpoint",default="raft_model/raft-things.pth")
        parser.add_argument('--path', help="dataset for evaluation",default="demo_video/output.mp4")
        parser.add_argument('--folder_original_path', help="dataset for evaluation_frames",default="frame/000009")
        parser.add_argument('--small', action='store_true', help='use small model')
        parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
        parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
        parser.add_argument('--folder_optical_flow_path',help="the results to save",default="optical_result/000009")
        parser.add_argument(
            "-mop",
            "--model_optical_flow_path",
            type=str,
            default="checkpoints/optical.pth",
        )
        parser.add_argument(
            "-mor",
            "--model_original_path",
            type=str,
            default="checkpoints/original.pth",
        )
        parser.add_argument(
            "-t",
            "--threshold",
            type=float,
            default=0.5,
        )
        parser.add_argument("--use_cpu", action="store_true", help="uses gpu by default, turn on to use cpu")
        parser.add_argument("--arch", type=str, default="resnet50")
        parser.add_argument("--aug_norm", type=str2bool, default=True)
        args = parser.parse_args()
        args.path = file_path
    
        OF_gen(args)
        
        return JSONResponse(content={
            "filename": new_filename,
            "message": "Video uploaded and processed successfully"
        }, status_code=200)
    
    except Exception as e:
        # 捕获异常并打印完整的 traceback
        print("An error occurred:")
        traceback.print_exc()
        return JSONResponse(content={
            "message": f"Failed to upload or process video. Error: {str(e)}"
        }, status_code=500)

DEVICE = 'cuda'
# DEVICE = 'cpu'  # Changed to 'cpu'


def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)


def viz(img, flo, folder_optical_flow_path, imfile1):
    img = img[0].permute(1,2,0).cpu().numpy()
    flo = flo[0].permute(1,2,0).cpu().numpy()
    
    # map flow to rgb image
    flo = flow_viz.flow_to_image(flo)
    img_flo = np.concatenate([img, flo], axis=0)

    # 使用 os.path 来处理文件路径
    content = os.path.basename(imfile1)
    folder_optical_flow_path = os.path.join(folder_optical_flow_path, content)
    print(folder_optical_flow_path)
    # cv2.imwrite(folder_optical_flow_path, flo)
    upload_url = "http://127.0.0.1:8200/returnpicture/"
    
    # 假设 flo 是您的图像数组
    # 将图像转换为 bytes
    _, img_encoded = cv2.imencode('.png', flo)
    img_bytes = img_encoded.tobytes()
    
    # 准备 HTTP POST 请求
    files = {'file': ('image.png', img_bytes, 'image/png')}
    
    try:
        response = requests.post(upload_url, files=files)
        response.raise_for_status()  # 如果请求失败，这将引发一个异常
        print(f"Image uploaded successfully. Server response: {response.text}")
    except requests.exceptions.RequestException as e:
        print(f"Failed to upload image. Error: {e}")


def video_to_frames(video_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_filename = os.path.join(output_folder, f"frame_{frame_count:05d}.png")
        cv2.imwrite(frame_filename, frame)
        frame_count += 1
    
    cap.release()

    images = glob.glob(os.path.join(output_folder, '*.png')) + \
             glob.glob(os.path.join(output_folder, '*.jpg'))
    images = sorted(images)
    
    return images


# generate optical flow images
def OF_gen(args):
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model, map_location=torch.device(DEVICE)))

    model = model.module
    model.to(DEVICE)
    model.eval()

    if not os.path.exists(args.folder_optical_flow_path):
        os.makedirs(args.folder_optical_flow_path)
        print(f'{args.folder_optical_flow_path}')

    with torch.no_grad():

        images = video_to_frames(args.path, args.folder_original_path)
        images = natsorted(images)

        for imfile1, imfile2 in zip(images[:-1], images[1:]):
            image1 = load_image(imfile1)
            image2 = load_image(imfile2)

            padder = InputPadder(image1.shape)
            image1, image2 = padder.pad(image1, image2)

            flow_low, flow_up = model(image1, image2, iters=20, test_mode=True)

            viz(image1, flow_up,args.folder_optical_flow_path,imfile1)


if __name__ == "__main__":
    try:
        uvicorn.run(app, host="0.0.0.0", port=8100)
    except Exception as e:
        print("An error occurred while starting the server:")
        traceback.print_exc()
        sys.exit(1)

