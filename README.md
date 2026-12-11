# Facial Emotion Recognition (Pattern Recognition)

Aplikasi web klasifikasi ekspresi emosi wajah berbasis Flask yang menggabungkan ekstraksi fitur deep learning **EfficientNetB0** dengan reduksi dimensi **PCA** dan klasifikasi **SVM**.

## Cara Kerja Pipeline
1. Gambar wajah yang diunggah dibaca dengan OpenCV, dikonversi ke RGB, dan diubah ukurannya ke `224x224`.
2. Ekstraksi fitur dilakukan menggunakan `EfficientNetB0` (pre-trained ImageNet, global average pooling).
3. Vektor fitur ditransformasi menggunakan model PCA (`pca.pkl`) lalu diklasifikasikan oleh model SVM (`svm_model_pca.pkl`) beserta probabilitas tiap kelas emosi.

## Struktur Proyek
- `app.py` : Server Flask dan fungsi inferensi `predict_emotion()`.
- `pca.pkl`, `svm_model_pca.pkl`, `label_encoder.pkl`, `X_train_pca.npy` : Artefak model terlatih.
- `templates/` & `static/` : Antarmuka web unggah gambar dan tampilan hasil prediksi.
- `dockerfile` & `requirements.txt` : Konfigurasi container untuk deployment dengan Gunicorn.

## Teknologi
- Python, Flask, Gunicorn
- TensorFlow / Keras (EfficientNetB0), OpenCV, scikit-learn (PCA + SVM), NumPy, Joblib, SHAP

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
python app.py
```
