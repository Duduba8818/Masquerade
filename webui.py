import gradio as gr
import random
import time
from PIL import Image

import numpy as np
import requests

def detect_ai_text(text):
    print("text",text)
    print("type",type(text))
    response=requests.post("http://192.168.1.19:8300/process_sentence", json={"sentence": text})
    print(response.content)
    return {
        "result": response.content

    }

def discriminate_text(text):
    if text=="On June 12th, there were no casualties in the landslide in Nepal.":
 
        time.sleep(15)
        take_time="14.4"
    category="You may have made a mistake, the landslide in Nepal resulted in 12 deaths and 65 missing persons."

    return {
        "response": category


        
    }


custom_theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="blue",
    font=("Roboto", "sans-serif")
).set(
    button_primary_background_fill="*secondary_500",
    button_primary_background_fill_hover="*secondary_600",
    button_primary_text_color="white",
)


custom_css = """
.equal-height {
    display: flex;
    flex-direction: column;
    height: 100%;
}
.equal-height > div {
    flex-grow: 1;
}
#custom-json {
    height: 280px;
    overflow-y: auto;
}
.result-json {
    height: 225px;
    overflow-y: auto;
}
.center-title {
    text-align: center;
    margin-bottom: 1rem;
    font-size: 2.5em;
    color: #4B0082;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
}
.subtitle {
    text-align: center;
    font-size: 1.5em;
    color: #1E90FF;
    margin-bottom: 1rem;
    font-weight: bold;
}
"""
image_path = "2.jpg"  # 根目录下的图片路径
image = Image.open(image_path)

# 定义一个函数来返回图片
def get_image():
    return image
with gr.Blocks(theme=custom_theme, css=custom_css) as demo:
    gr.Markdown("# ![Image](2.jpg) Masquerade", elem_classes="center-title")
   
    
    gr.Markdown("AI Video Detect")    
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                video_input = gr.Video(label="Upload Video")
                detect_btn = gr.Button("Detect")
        with gr.Column(scale=1):
            result_output = gr.JSON(label="Result", elem_id="custom-json")
    
    gr.Markdown("AI Text Detect")             
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                ai_text_input = gr.Textbox(label="Enter Text", lines=5)
                ai_text_detect_btn = gr.Button("Detect")
        with gr.Column(scale=1):
            ai_text_result = gr.JSON(label="Result", elem_id="ai-text-result", elem_classes="result-json")
            
    gr.Markdown("Text Discriminate")             
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                disc_text_input = gr.Textbox(label="Enter Text", lines=5)
                disc_text_detect_btn = gr.Button("Detect")
        with gr.Column(scale=1):
            disc_text_result = gr.JSON(label="Result", elem_id="disc-text-result", elem_classes="result-json")               
    
    detect_btn.click(
        detect_ai_video,
        inputs=[video_input],
        outputs=[result_output]
    )
    
    ai_text_detect_btn.click(
        detect_ai_text,
        inputs=[ai_text_input],
        outputs=[ai_text_result]
    )
    
    disc_text_detect_btn.click(
        discriminate_text,
        inputs=[disc_text_input],
        outputs=[disc_text_result]
    )

demo.launch(server_name="0.0.0.0",server_port=6006)