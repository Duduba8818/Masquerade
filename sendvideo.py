import requests
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed




import sys
import argparse
import os
import cv2
import glob
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm
from openvino.runtime import Core, AsyncInferQueue
import time
import openvino
sys.path.append('core')
from raft import RAFT
from utils import flow_viz
from utils.utils import InputPadder
from natsort import natsorted





def send_video_streaming(video_path, upload_url, chunk_size=8192):
    try:
        video_size = os.path.getsize(video_path)
        headers = {'Content-Type': 'application/octet-stream'}
        
        with open(video_path, 'rb') as video_file:
            with requests.post(upload_url, data=stream_file(video_file, chunk_size), headers=headers) as response:
                response.raise_for_status()
                print(f"Video uploaded successfully. Server response: {response.text}")
                return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Failed to upload video. Error: {e}")
        return None

def stream_file(file, chunk_size):
    while True:
        data = file.read(chunk_size)
        if not data:
            break
        yield data



DEVICE = 'CPU'
RAFT_DEVICE = 'cpu'

def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(RAFT_DEVICE)

def viz(img, flo, folder_optical_flow_path, imfile1):
    img = img[0].permute(1, 2, 0).cpu().numpy()
    flo = flo[0].permute(1, 2, 0).cpu().numpy()
    
    flo = flow_viz.flow_to_image(flo)
    img_flo = np.concatenate([img, flo], axis=0)

    parts = os.path.split(imfile1)
    content = parts[1]
    folder_optical_flow_path = os.path.join(folder_optical_flow_path, content.strip())
    print(folder_optical_flow_path)
    cv2.imwrite(folder_optical_flow_path, flo)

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

def OF_gen(args):

    if not os.path.exists(args.folder_optical_flow_path):
        os.makedirs(args.folder_optical_flow_path)
        print(f'{args.folder_optical_flow_path}')

    with torch.no_grad():
        images = video_to_frames(args.path, args.folder_original_path)
        images = natsorted(images)

def load_openvino_model(model_path):
    core = Core()
    print(f"Available devices: {core.available_devices}")
    model = core.read_model(model_path)
    compiled_model = core.compile_model(model, "CPU")
    return compiled_model

def preprocess_image(img_path, trans, aug_norm):
    img = Image.open(img_path).convert("RGB")
    img = trans(img)
    if aug_norm:
        img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return img.unsqueeze(0).numpy()

def process_images_async(model, file_list, trans, aug_norm, batch_size=4):
    infer_queue = AsyncInferQueue(model, jobs=batch_size)
    results = []
    
    def completion_callback(infer_request, user_data):
        results.extend(infer_request.get_output_tensor().data[0])

    infer_queue.set_callback(completion_callback)

    for i in range(0, len(file_list), batch_size):
        batch = file_list[i:i+batch_size]
        preprocessed = [preprocess_image(img_path, trans, aug_norm) for img_path in batch]
        for img in preprocessed:
            infer_queue.start_async({0: img})
    
    infer_queue.wait_all()
    
    return np.array(results)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help="restore checkpoint", default="raft_model/raft-things.pth")
    parser.add_argument('--path', help="dataset for evaluation", default="./finalvideo/fake3-300.mp4")
    parser.add_argument('--folder_original_path', help="dataset for evaluation_frames", default="frame/0000001")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficient correlation implementation')
    parser.add_argument('--folder_optical_flow_path', help="the results to save", default="optical_result/0000001")
    parser.add_argument("--optical_ir", type=str, default="optical.xml", help="Path to OpenVINO IR for optical flow model")
    parser.add_argument("--original_ir", type=str, default="original.xml", help="Path to OpenVINO IR for original model")
    parser.add_argument("-t", "--threshold", type=float, default=0.5)
    parser.add_argument("--aug_norm", type=lambda x: (str(x).lower() == 'true'), default=True)
    args = parser.parse_args()

    print(f"OpenVINO version: {openvino.__version__}")
    s = time.time()
    video_path="./finalvideo/fake3-300.mp4"
    upload_url="http://127.0.0.1:8100/upload_video_stream/"
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_upload = executor.submit(send_video_streaming, video_path, upload_url)
        future_split = executor.submit(OF_gen(args))

    

    model_op = load_openvino_model(args.optical_ir)
    model_or = load_openvino_model(args.original_ir)

    trans = transforms.Compose((
        transforms.CenterCrop((448, 448)),
        transforms.ToTensor(),
    ))

    print("*" * 30)

    original_subsubfolder_path = args.folder_original_path
    optical_subsubfolder_path = args.folder_optical_flow_path
                    
    original_file_list = sorted(glob.glob(os.path.join(original_subsubfolder_path, "*.jpg")) + 
                                glob.glob(os.path.join(original_subsubfolder_path, "*.png")) + 
                                glob.glob(os.path.join(original_subsubfolder_path, "*.JPEG")))
    
    original_results = process_images_async(model_or, original_file_list, trans, args.aug_norm)
    original_predict = np.mean(1 / (1 + np.exp(-original_results)))
    print("original prob", original_predict)
                    
    optical_file_list = sorted(glob.glob(os.path.join(optical_subsubfolder_path, "*.jpg")) + 
                               glob.glob(os.path.join(optical_subsubfolder_path, "*.png")) + 
                               glob.glob(os.path.join(optical_subsubfolder_path, "*.JPEG")))
    
    optical_results = process_images_async(model_op, optical_file_list, trans, args.aug_norm)
    optical_predict = np.mean(1 / (1 + np.exp(-optical_results)))
    print("optical prob", optical_predict)
                    
    predict = original_predict * 0.5 + optical_predict * 0.5
    print(f"predict:{predict}")
    if predict < args.threshold:
        print("Real video")
    else:
        print("Fake video")
    e = time.time()
    print("Total time:", e - s)

























# result = send_video_streaming("./demo_video/output.mp4", "http://127.0.0.1:8100/upload_video_stream/")
# picture=splitframe()
# #上面两个可以同时执行，发送请求后，继续开始切分视频帧数,不必阻塞，然后等到result返回，picture也切分好，就可以往下process
# process(result,picture)