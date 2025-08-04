import sys
import torch
import argparse
import os
from openvino.runtime import serialize
from openvino.tools.mo import convert_model


sys.path.append('core')
sys.path.append('.')


from raft import RAFT
from utils.utils import InputPadder

class RAFTWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image1, image2):
        _, flow_up = self.model(image1, image2, iters=20, test_mode=True)
        return flow_up

def convert_raft_model(model_path, model_name, args):

    model = torch.nn.DataParallel(RAFT(args))
    

    state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    if "module" in state_dict:
        state_dict = state_dict["module"]
    model.load_state_dict(state_dict)
    

    model = model.module.to('cpu')
    model.eval()


    wrapped_model = RAFTWrapper(model)

  
    dummy_input1 = torch.randn(1, 3, 436, 1024, device='cpu')
    dummy_input2 = torch.randn(1, 3, 436, 1024, device='cpu')


    onnx_path = f"{model_name}.onnx"
    torch.onnx.export(wrapped_model, (dummy_input1, dummy_input2), onnx_path,
                      input_names=['image1', 'image2'],
                      output_names=['flow_up'],
                      opset_version=11,
                      dynamic_axes={'image1': {2: 'height', 3: 'width'},
                                    'image2': {2: 'height', 3: 'width'},
                                    'flow_up': {2: 'height', 3: 'width'}})

 
    ov_model = convert_model(input_model=onnx_path)


    serialize(ov_model, f"{model_name}.xml", f"{model_name}.bin")


    os.remove(onnx_path)
    print(f"RAFT model {model_name} converted successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert RAFT PyTorch model to OpenVINO IR")
    parser.add_argument("--model", type=str, required=True, help="Path to the RAFT model")
    parser.add_argument("--small", action="store_true", help="Use small model")
    parser.add_argument("--mixed_precision", action="store_true", help="Use mixed precision")
    parser.add_argument("--alternate_corr", action="store_true", help="Use efficient correlation implementation")
    args = parser.parse_args()

    convert_raft_model(args.model, "raft", args)
    print("Conversion completed.")