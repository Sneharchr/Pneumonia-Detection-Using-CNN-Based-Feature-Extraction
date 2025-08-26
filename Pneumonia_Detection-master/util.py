import numpy as np
from tensorflow.keras.preprocessing import image
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def preprocess_image(path):
    img = image.load_img(path, target_size=(150, 150))
    img_array = image.img_to_array(img)
    return np.expand_dims(img_array, axis=0)

def generate_report(y_true, y_pred, labels):
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    return report, cm.tolist(), acc