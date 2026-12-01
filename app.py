
import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
import time

model = tf.keras.models.load_model("pneumonia_cnn_augmented.keras")

def predict_pneumonia(image):
    if image is None:
        return None

    image = image.convert("L").resize((128, 128))
    img = np.array(image, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=(0, -1))

    start = time.perf_counter()
    prediction = model.predict(img, verbose=0)[0][0]
    inference_time = (time.perf_counter() - start) * 1000

    probabilities = {
        "NORMAL": float(1 - prediction),
        "PNEUMONIA": float(prediction)
    }

    return probabilities, (
        f"Prediction: {max(probabilities, key=probabilities.get)}\n"
        f"Inference time: {inference_time:.2f} ms\n"
        "Academic demonstration only. Not intended for medical diagnosis."
    )

with gr.Blocks(title="Pneumonia Classification Using CNN") as demo:
    gr.Markdown("# Pneumonia Classification Using CNN")
    gr.Markdown("Upload a chest X-ray image to classify it as NORMAL or PNEUMONIA.")

    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload Chest X-ray")
        output = gr.Label(label="Class Probabilities")

    result = gr.Textbox(label="Result")
    classify = gr.Button("Classify", variant="primary")
    clear = gr.ClearButton([image_input, output, result])

    classify.click(
        predict_pneumonia,
        inputs=image_input,
        outputs=[output, result]
    )

    gr.Markdown("Academic demonstration only. Not intended for medical diagnosis.")

demo.launch()
