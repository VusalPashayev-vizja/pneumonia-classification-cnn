# pneumonia-classification-cnn
Pneumonia Classification Using Customized CNN and Chest X-ray Images
# Human Disease Classification Using Customized CNN

## Pneumonia Classification Using Chest X-ray Images

### Project Description
This project develops a customized Convolutional Neural Network (CNN) to classify chest X-ray images into two categories:
- NORMAL
- PNEUMONIA

The application uses TensorFlow/Keras for model development and Gradio for the web interface.

### Technologies Used
- Python
- TensorFlow / Keras
- CNN
- NumPy
- Pillow
- Matplotlib
- Scikit-learn
- Gradio
- Google Colab

### Model Architecture
- Input: 128 × 128 × 1 grayscale image
- Conv2D: 32 filters
- Conv2D: 64 filters
- Conv2D: 128 filters
- MaxPooling layers
- Dropout: 0.5
- Dense: 128 neurons
- Output: Sigmoid

Data augmentation was applied to the training dataset only.

### Final Test Results

| Metric | Result |
|---|---:|
| Test Accuracy | 89.90% |
| Test Loss | 0.2768 |
| NORMAL Precision | 91.30% |
| PNEUMONIA Precision | 89.21% |
| Sensitivity | 95.38% |
| Specificity | 80.77% |
| NORMAL F1-score | 85.71% |
| PNEUMONIA F1-score | 92.19% |

### Project Files
- `Human_Disease_Classification_CNN.ipynb` – Google Colab notebook
- `app.py` – Gradio web application
- `requirements.txt` – Python dependencies
- `pneumonia_cnn_augmented.keras` – Trained model (stored separately due to GitHub upload size limit)

### Web Application
The application allows users to upload chest X-ray images and view predicted classes and probability scores.

### Disclaimer
This project is intended solely for academic and research purposes. It is not clinically validated and must not be used for medical diagnosis or treatment decisions.

## Trained Model

The trained CNN model is available on Google Drive:

[Download pneumonia_cnn_augmented.keras](https://drive.google.com/file/d/1VBMhxr5fUXzzaxKPeWwMZ7N7z-ZolU2x/view?usp=sharing)

To run the application locally, download the model and place it in the same directory as `app.py`.

**Note:** This project is for academic purposes only and is not intended for medical diagnosis.
