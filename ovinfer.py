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
from openvino.runtime import Core
import time
sys.path.append('core')
from raft import RAFT
from utils import flow_viz
from utils.utils import InputPadder
from natsort import natsorted

DEVICE = 'cpu'  # OpenVINO uses CPU by default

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

            viz(image1, flow_up, args.folder_optical_flow_path, imfile1)

def load_openvino_model(model_path):
    ie = Core()
    model = ie.read_model(model_path)
    compiled_model = ie.compile_model(model, DEVICE)
    return compiled_model

if __name__ == '__main__':
    s=time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help="restore checkpoint", default="raft_model/raft-things.pth")
    parser.add_argument('--path', help="dataset for evaluation", default="video/000000.mp4")
    parser.add_argument('--folder_original_path', help="dataset for evaluation_frames", default="frame/000000")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
    parser.add_argument('--folder_optical_flow_path', help="the results to save", default="optical_result/000000")
    parser.add_argument("--optical_ir", type=str, default="optical.xml", help="Path to OpenVINO IR for optical flow model")
    parser.add_argument("--original_ir", type=str, default="original.xml", help="Path to OpenVINO IR for original model")
    parser.add_argument("-t", "--threshold", type=float, default=0.5)
    parser.add_argument("--aug_norm", type=lambda x: (str(x).lower() == 'true'), default=True)
    args = parser.parse_args()

    OF_gen(args)

    # Load OpenVINO models
    model_op = load_openvino_model(args.optical_ir)
    model_or = load_openvino_model(args.original_ir)

    trans = transforms.Compose(
        (
            transforms.CenterCrop((448,448)),
            transforms.ToTensor(),
        )
    )

    print("*" * 30)

    original_subsubfolder_path = args.folder_original_path
    optical_subsubfolder_path = args.folder_optical_flow_path
                    
    # RGB frame detection
    original_file_list = sorted(glob.glob(os.path.join(original_subsubfolder_path, "*.jpg")) + 
                                glob.glob(os.path.join(original_subsubfolder_path, "*.png")) + 
                                glob.glob(os.path.join(original_subsubfolder_path, "*.JPEG")))
    original_prob_sum = 0
    for img_path in tqdm(original_file_list, dynamic_ncols=True, disable=len(original_file_list) <= 1):
        img = Image.open(img_path).convert("RGB")
        img = trans(img)
        if args.aug_norm:
            img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        in_tens = img.unsqueeze(0).numpy()
        
        # OpenVINO inference
        output = model_or(in_tens)[model_or.output(0)]
        prob = 1 / (1 + np.exp(-output[0][0]))  # Sigmoid
        original_prob_sum += prob
                        
    original_predict = original_prob_sum / len(original_file_list)
    print("original prob", original_predict)
                    
    # Optical flow detection
    optical_file_list = sorted(glob.glob(os.path.join(optical_subsubfolder_path, "*.jpg")) + 
                               glob.glob(os.path.join(optical_subsubfolder_path, "*.png")) + 
                               glob.glob(os.path.join(optical_subsubfolder_path, "*.JPEG")))
    optical_prob_sum = 0
    for img_path in tqdm(optical_file_list, dynamic_ncols=True, disable=len(original_file_list) <= 1):
        img = Image.open(img_path).convert("RGB")
        img = trans(img)
        if args.aug_norm:
            img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        in_tens = img.unsqueeze(0).numpy()

        # OpenVINO inference
        output = model_op(in_tens)[model_op.output(0)]
        prob = 1 / (1 + np.exp(-output[0][0]))  # Sigmoid
        optical_prob_sum += prob

    optical_predict = optical_prob_sum / len(optical_file_list)
    print("optical prob", optical_predict)
                    
    predict = original_predict * 0.5 + optical_predict * 0.5
    print(f"predict:{predict}")
    if predict < args.threshold:
        print("Real video")
    else:
        print("Fake video")
    e=time.time()
    print("time",e-s)