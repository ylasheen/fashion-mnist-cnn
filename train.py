import gzip
import numpy as np
import tensorflow as tf

def load_images(path):
    with gzip.open(path, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 28, 28, 1)

def load_labels(path):
    with gzip.open(path, 'rb') as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)

x_train = load_images("data/train-images-idx3-ubyte.gz")
y_train = load_labels("data/train-labels-idx1-ubyte.gz")
x_test = load_images("data/t10k-images-idx3-ubyte.gz")
y_test = load_labels("data/t10k-labels-idx1-ubyte.gz")

print("train:", x_train.shape, "test:", x_test.shape)

class_names = ["T-shirt/top","Trouser","Pullover","Dress","Coat",
               "Sandal","Shirt","Sneaker","Bag","Ankle boot"]

model = tf.keras.models.Sequential([
    tf.keras.Input(shape=(28, 28, 1)),
    tf.keras.layers.Rescaling(1./255),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax'),
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = model.fit(x_train, y_train, epochs=8, validation_data=(x_test, y_test), batch_size=128, verbose=2)

model.save("fashion_model.keras")
print("FINAL train_acc:", history.history["accuracy"][-1])
print("FINAL val_acc:", history.history["val_accuracy"][-1])
