
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from src.model import create_model


# 1. Load dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()


# 2. Normalize images
X_train = X_train / 255.0
X_test = X_test / 255.0


# 3. Build and train model
model = create_model()

model.fit(X_train, y_train, epochs=5)


# 4. Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print(f"Accuracy: {accuracy * 100:.2f}%")


# 5. Random prediction
index = np.random.randint(len(X_test))

prediction = np.argmax(
    model.predict(X_test[index:index+1], verbose=0)
)

plt.imshow(X_test[index], cmap='gray')
plt.title(f"Predicted: {prediction} | Actual: {y_test[index]}")
plt.axis('off')
plt.show()


# 6. Save trained model
model.save("models/digit_model.keras")
