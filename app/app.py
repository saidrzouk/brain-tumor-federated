"""Gradio interface for brain MRI classification."""

from __future__ import annotations

import os

import gradio as gr

from predict import CLASSES, MODELS, default_model, predict


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Brain MRI Classifier", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Brain MRI Classifier\n"
            "Upload an MRI scan and choose a model to classify it. "
            "*Research prototype, not a medical diagnosis.*"
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="MRI image", height=360)
                model_choice = gr.Dropdown(
                    choices=list(MODELS), value=default_model(), label="Model"
                )
                button = gr.Button("Classify", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=len(CLASSES), label="Class probabilities")
                message = gr.Markdown()

        button.click(predict, [image, model_choice], [label, message])
        image.change(predict, [image, model_choice], [label, message])
        model_choice.change(predict, [image, model_choice], [label, message])
    return demo


if __name__ == "__main__":
    build_demo().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
