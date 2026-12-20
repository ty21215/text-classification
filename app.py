import os
import urllib.request

# 清除代理环境变量，防止 localhost 访问被拦截
for k in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]:
    os.environ.pop(k, None)
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"
urllib.request.getproxies = lambda: {}

import torch
import gradio as gr
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification

model_dir = "experiments"

# 加载模型
config = AutoConfig.from_pretrained(model_dir)
if config.num_labels == 2:
    config.id2label = {0: "0", 1: "1"}
    config.label2id = {"0": 0, "1": 1}

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir, config=config)
model.eval()

def inference(input_text):
    if not input_text or not input_text.strip():
        return "请输入文本"
    inputs = tokenizer(
        [input_text],
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_class_id = logits.argmax(dim=-1).item()
    return str(model.config.id2label.get(predicted_class_id, predicted_class_id))

# 网页界面
with gr.Blocks() as demo:
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(placeholder="Insert your prompt here:", label="Input Text", lines=2)
            answer = gr.Textbox(lines=1, label="Output Label")
            generate_bt = gr.Button("Submit", variant="primary")
    generate_bt.click(fn=inference, inputs=[input_text], outputs=[answer], show_progress=True)
    gr.Examples(
        examples=[
            ["My last two weather pics from the storm on August 2nd. People packed up real fast after the temp dropped and winds picked up."],
            ["Lying Clinton sinking! Donald Trump singing: Let's Make America Great Again!"],
        ],
        inputs=[input_text],
    )

demo.queue()

# 自动区分本地运行与 Hugging Face Spaces 云端运行
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)