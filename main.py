from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from werkzeug.utils import secure_filename
import numpy as np
import os

app = Flask(__name__)

# Load model
model = load_model("brain_tumor_model.h5")

# Labels
class_labels = [ 'glioma', 'meningioma', 'notumor','pituitary',]

# Upload folder
UPLOAD_FOLDER = os.path.join(app.root_path, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def predict_tumor(image_path):
    IMAGE_SIZE = 128

    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)

    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = float(np.max(predictions))

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score

    return f"Tumor: {class_labels[predicted_class_index]}", confidence_score


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':

        if 'file' not in request.files:
            return render_template('index.html', result="No file selected")

        file = request.files['file']

        if file.filename == '':
            return render_template('index.html', result="No file selected")

        filename = secure_filename(file.filename)

        file_location = os.path.join(
            app.config['UPLOAD_FOLDER'],
            filename
        )

        file.save(file_location)

        result, confidence = predict_tumor(file_location)

        return render_template(
            'index.html',
            result=result,
            confidence=round(confidence * 100, 2),
            file_path=f'/uploads/{filename}'
        )

    return render_template('index.html', result=None)


@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(
        app.config['UPLOAD_FOLDER'],
        filename
    )


if __name__ == '__main__':
    app.run(debug=True)