
import tensorflow as tf
import gradio as gr

from src.processing import preprocess_image


# 1. Load trained model
model = tf.keras.models.load_model("models/digit_model.keras")


# 2. Prediction function
def predict_digit(image):
    image = preprocess_image(image)

    if image is None:
        return {"No drawing": 1.0}

    prediction = model.predict(image, verbose=0)[0]

    return {str(i): float(prediction[i]) for i in range(10)}


# 3. Create drawing interface
demo = gr.Interface(
    fn=predict_digit,
    inputs=gr.Sketchpad(
        type="numpy",
        image_mode="L",
        canvas_size=(280, 280)
    ),
    outputs=gr.Label(num_top_classes=10),
    title="Handwritten Digit Recognizer",
    description="Draw a digit from 0 to 9 and let the AI predict it."
)


# 4. Launch interface
demo.launch(share=True)
