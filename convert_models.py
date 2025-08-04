import sys
import torch
import argparse
import os
from openvino.runtime import serialize
from openvino.tools.mo import convert_model


sys.path.append('core')
sys.path.append('.')  


from utils1.utils import get_network, str2bool, to_cuda

def convert_pytorch_model(model_path, model_name, args):
    
    model = get_network(args.arch)
    
  
    state_dict = torch.load(model_path, map_location="cpu")
    if "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict)
    model.eval()

   
    dummy_input = torch.randn(1, 3, 448, 448)

   
    onnx_path = f"{model_name}.onnx"
    torch.onnx.export(model, dummy_input, onnx_path, opset_version=11)

   
    ov_model = convert_model(input_model=onnx_path)
    
   
    serialize(ov_model, f"{model_name}.xml", f"{model_name}.bin")


    os.remove(onnx_path)

    print(f"Model {model_name} converted successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PyTorch models to OpenVINO IR")
    parser.add_argument("--optical", type=str, required=True, help="Path to the optical flow model")
    parser.add_argument("--original", type=str, required=True, help="Path to the original model")
    parser.add_argument("--arch", type=str, default="resnet50", help="Architecture of the model")
    parser.add_argument("--use_cpu", action="store_true", help="Use CPU for conversion")
    args = parser.parse_args()

    convert_pytorch_model(args.optical, "optical", args)
    convert_pytorch_model(args.original, "original", args)

    print("Conversion completed.")
