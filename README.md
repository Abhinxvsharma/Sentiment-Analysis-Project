<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=200&section=header&text=Sentiment%20Analysis&fontSize=50&fontColor=fff&animation=twinkling&fontAlignY=35&desc=ANN%20%7C%20CNN%20%7C%20RNN%20%7C%20LSTM%20%7C%20GRU%20on%2050K%20IMDB%20Reviews&descAlignY=60&descSize=18"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io)
[![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)

<br/>

[![GitHub stars](https://img.shields.io/github/stars/Abhinxvsharma/Sentiment-Analysis-Project?style=social)](https://github.com/Abhinxvsharma/Sentiment-Analysis-Project/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/Abhinxvsharma/Sentiment-Analysis-Project?style=social)](https://github.com/Abhinxvsharma/Sentiment-Analysis-Project/network)

<br/>

> 🧠 **Trained & compared 5 deep learning architectures on 50,000 IMDB movie reviews**
> and deployed the best model **(GRU — 84.75% accuracy)** as a real-time web app using **FastAPI + Streamlit**

</div>

---

## 📌 Table of Contents

- [Live App Demo](#-live-app-demo)
- [Dataset Overview](#-dataset-overview)
- [Model Results](#-model-results)
- [Project Structure](#-project-structure)
- [Tech Stack](#️-tech-stack)
- [Installation](#-installation)
- [How to Run](#️-how-to-run)
- [API Reference](#-api-reference)
- [Future Enhancements](#-future-enhancements)
- [Author](#-author)

---

## 🎬 Live App Demo

<div align="center">

![App Demo](https://raw.githubusercontent.com/Abhinxvsharma/Sentiment-Analysis-Project/main/app_demo.png)

*Real-time sentiment prediction — type any movie review and get instant results with confidence score!*

</div>

### ✨ App Features
- 📝 Type your own movie review or use example buttons
- 🎯 Get instant **Positive / Negative** prediction
- 📊 See **confidence score** and **raw prediction score**
- 📈 Word count and detailed metrics displayed
- 🎨 Clean dark UI with sidebar model info

---

## 📊 Dataset Overview

<div align="center">

![IMDB Dataset Overview](https://raw.githubusercontent.com/Abhinxvsharma/Sentiment-Analysis-Project/main/dataset_overview.png)

</div>

| Property | Value |
|:---------|:-----:|
| Dataset | IMDB Movie Reviews |
| Total Reviews | 50,000 |
| Training Set | 25,000 |
| Testing Set | 25,000 |
| Positive Reviews | 12,500 per split |
| Negative Reviews | 12,500 per split |
| Vocabulary Size | 10,000 words |
| Max Review Length | 200 tokens |

---

## 🏆 Model Results

<div align="center">

![Model Comparison](https://raw.githubusercontent.com/Abhinxvsharma/Sentiment-Analysis-Project/main/model_comparison.png)

</div>

<div align="center">

| Model | Test Accuracy | Test Loss | Training Time | Epochs | Parameters |
|:-----:|:------------:|:---------:|:-------------:|:------:|:----------:|
| ANN | 80.96% | 0.4138 | 42.3s | 5 | 3.95M |
| CNN | 83.74% | 0.3838 | 40.4s ⚡ | 5 | 714K |
| RNN | 49.93% | 0.6935 | 57.7s | 6 | 653K |
| LSTM | 50.26% | 0.6924 | 341.3s | 6 | 792K |
| 🥇 **GRU** | **84.75%** | **0.3709** | 326.8s | 7 | 755K |

</div>

### 💡 Key Takeaways

- **GRU** achieved the **best accuracy (84.75%)** with the **lowest loss (0.3709)**
- **CNN** was the **fastest model** (40.4s) with competitive accuracy (83.74%) — best accuracy-speed tradeoff
- **RNN & LSTM** suffered from **vanishing gradient** on this dataset and couldn't learn meaningful patterns
- **ANN** performed surprisingly well as a baseline (80.96%) despite having no sequence awareness

---

## 🏗️ How It Works

```
┌──────────────────────────────────────────────────────┐
│                    User Input                         │
│         "This movie was absolutely fantastic!"        │
└────────────────────────┬─────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────┐
│               Text Preprocessing                      │
│   Tokenize → Encode (word index) → Pad (len=200)     │
└────────────────────────┬─────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────┐
│                  GRU Model                            │
│   Embedding(10K,64) → GRU(128) → Dense → Sigmoid     │
└────────────────────────┬─────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────┐
│              FastAPI Backend                          │
│         POST /predict → JSON Response                 │
└────────────────────────┬─────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────┐
│            Streamlit Frontend                         │
│     POSITIVE 😊  |  Confidence: 99.76%               │
└──────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
📦 Sentiment-Analysis-Project
 ┣ 📓 sentiment_analysis.ipynb   ← Full training notebook (all 5 models)
 ┣ 🚀 main.py                    ← FastAPI backend
 ┣ 🎨 predict_streamlit.py       ← Streamlit frontend
 ┣ 🤖 best_model_GRU.keras       ← Deployed model ⭐
 ┣ 🤖 ANN_model.keras
 ┣ 🤖 CNN_model.keras
 ┣ 🤖 RNN_model.keras
 ┣ 🤖 LSTM_model.keras
 ┣ 🤖 GRU_model.keras
 ┣ 📊 app_demo.png               ← App screenshot
 ┣ 📊 dataset_overview.png
 ┣ 📊 model_comparison.png
 ┣ 📊 model_comparison.csv
 ┣ 📋 requirements.txt
 ┗ 📖 README.md
```

---

## 🛠️ Tech Stack

<div align="center">

| Layer | Technology |
|:------|:----------:|
| Language | Python 3.8+ |
| Deep Learning | TensorFlow 2.10+ / Keras |
| Backend API | FastAPI + Uvicorn |
| Frontend UI | Streamlit |
| Data Processing | NumPy · Pandas |
| Visualization | Matplotlib · Seaborn |
| ML Utilities | Scikit-learn |
| Dataset | IMDB (built into Keras) |

</div>

---

## ⚙️ Installation

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/Abhinxvsharma/Sentiment-Analysis-Project.git
cd Sentiment-Analysis-Project
```

### 2️⃣ Create Virtual Environment
```bash
python -m venv myenv

# Windows
myenv\Scripts\activate

# Mac/Linux
source myenv/bin/activate
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ TensorFlow is large — installation may take **5–10 minutes**

---

## ▶️ How to Run

### 🚀 Web App (FastAPI + Streamlit)

**Terminal 1 — Backend:**
```bash
uvicorn main:app --reload
```
```
✅ API Live at   → http://localhost:8000
📖 Docs at       → http://localhost:8000/docs
```

**Terminal 2 — Frontend:**
```bash
streamlit run predict_streamlit.py
```
```
✅ App Live at   → http://localhost:8501
```

### 📓 Train Models Yourself
```bash
# Open sentiment_analysis.ipynb in VS Code
# Select Python interpreter (myenv)
# Click Run All — dataset auto-downloads (~17MB)
```

| Hardware | Expected Time |
|:---------|:-------------:|
| CPU | 10–30 minutes |
| GPU | 3–5 minutes |

---

## 📡 API Reference

### `GET /`
```json
{
  "message": "🎬 Sentiment Analysis API chal rahi hai!",
  "usage": "POST /predict mein review bhejo"
}
```

### `POST /predict`

**Request:**
```json
{
  "review": "This movie was absolutely fantastic! Loved every moment.",
  "model_name": "GRU"
}
```

**Response:**
```json
{
  "sentiment": "POSITIVE 😊",
  "confidence": "99.76%",
  "raw_score": 0.9976,
  "model_used": "GRU",
  "review_words": 9
}
```

### `GET /models`
```json
{
  "models": ["ANN", "CNN", "RNN", "LSTM", "GRU"],
  "best_model": "GRU",
  "best_accuracy": "84.75%"
}
```

---

## 🔮 Future Enhancements

- [ ] 🤗 Add **BERT / Transformer** model for higher accuracy
- [ ] ☁️ Deploy backend to **Render** or **Railway**
- [ ] 🌐 Deploy frontend to **Streamlit Community Cloud**
- [ ] 🌍 Add **multilingual** support (Hindi, Spanish, etc.)
- [ ] 🔍 Integrate **SHAP/LIME** for model explainability
- [ ] 🐳 **Dockerize** the full application
- [ ] 📈 Add prediction **history & analytics dashboard**

---

## 👨‍💻 Author

<div align="center">

<img src="https://avatars.githubusercontent.com/Abhinxvsharma" width="100px" style="border-radius:50%"/>

### Abhinav Sharma

*Passionate about building AI/ML solutions that make a real-world impact* 🚀

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/abhinav-sharma-a73981382/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Abhinxvsharma)

</div>

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=100&section=footer"/>

**⭐ If you found this project helpful, please give it a star! ⭐**

*Made with ❤️ and lots of ☕*

</div>
