# Handwritten Digit Recognizer

A simple machine learning project that recognizes handwritten digits (0–9) using a neural network trained on the MNIST dataset.

## How It Works

- Uses the MNIST dataset to train a neural network.
- Normalizes image pixel values before training.
- Uses a neural network with one hidden layer containing 128 neurons.
- Processes user drawings into 28×28 images.
- Predicts the digit and displays the results through a Gradio interface.

## Installation

1. Clone the repository:

   ```bash
   git clone YOUR_REPOSITORY_URL
   cd Handwritten_Digit_Recognizer
   ```

2. Create and activate a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Running the Project

1. Train the model:

   ```bash
   python train.py
   ```

2. Launch the application:

   ```bash
   python app.py
   ```

3. Open the local Gradio URL displayed in your terminal and draw a digit to test the model.

## Technologies Used

- Python
- TensorFlow
- NumPy
- Matplotlib
- Gradio
- Pillow