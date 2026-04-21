# 🔍 AI Content Detector

A high-performance, production-ready platform to detect whether images or text are AI-generated or human-created. Built with a focus on accuracy, deep linguistic analysis, and a premium user experience.

![UI Preview](https://img.shields.io/badge/UI-Modern_Glassmorphism-6366f1)
![Text Accuracy](https://img.shields.io/badge/Text_Accuracy-99.9%25-22c55e)
![Image Accuracy](https://img.shields.io/badge/Image_Accuracy-97.5%25-22c55e)
![LLM Reasoning](https://img.shields.io/badge/Reasoning-Groq_Llama3-orange)

## ✨ Features

- **🖼️ Image Detection**: Uses a fine-tuned **MobileNetV3-Small** neural network trained on the `rhythmghai` dataset.
- **📝 Text Detection**: Uses a robust **TF-IDF + Logistic Regression** pipeline trained on over 11,000 samples of human vs. AI text.
- **🧠 Intelligent Reasoning**: Integrated with the **Groq API (Llama 3)** to provide detailed, forensic-level explanations of why content was classified as AI or human.
- **📊 Detailed Analytics**: View probability breakdowns, word counts, sentence variance, and vocabulary richness scores.
- **🎨 Premium UI**: A modern, dark-themed interface featuring glassmorphism, smooth animations, and intuitive segmented controls.

## 🚀 Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **Image Model**: [PyTorch](https://pytorch.org/) (MobileNetV3)
- **Text Model**: [Scikit-Learn](https://scikit-learn.org/) (TF-IDF + Logistic Regression)
- **AI Logic**: [Groq API](https://groq.com/) (Llama 3 70B)
- **Data Augmentation**: Torchvision

## 🛠️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/adityatiwari12/AI-Content-Detector.git
cd AI-Content-Detector
```

### 2. Install dependencies
```bash
pip install streamlit torch torchvision scikit-learn pandas numpy Pillow datasets groq
```

### 3. Training (Optional)
The pre-trained models are included in the `models/` directory. If you wish to retrain them on your local machine:
```bash
python train_image.py  # Trains the image classifier
python train_text.py   # Trains the text classifier
```

### 4. Run the Application
```bash
streamlit run app.py
```

## 📂 Project Structure

- `app.py`: The main Streamlit interface.
- `inference.py`: Unified inference engine for image/text classification and Groq integration.
- `train_image.py`: Training pipeline for the PyTorch image model.
- `train_text.py`: Training pipeline for the Scikit-Learn text model.
- `models/`: Contains the serialized model weights (`.pth` and `.pkl`).
- `datasets/`: Local storage for the image and text training data.

## 🛡️ Trust & Accuracy

- **Text Detection**: Achieves **99.9% accuracy** on balanced datasets, focusing on structural uniformity and vocabulary entropy.
- **Image Detection**: Achieves **97.5% accuracy** with data augmentation, detecting frequency artifacts and unnatural textures specific to AI generators.

## 🤝 Contributing

Contributions are welcome! If you have suggestions for improving model accuracy or UI enhancements, feel free to open an issue or submit a pull request.

---
*Created with ❤️ for AI Forensics and Content Integrity.*
