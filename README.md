# 🎬 Sentiment Analysis — ANN vs CNN vs RNN vs LSTM vs GRU

## Project Overview
IMDB Movie Reviews (50,000 reviews) pe 5 deep learning models ka comparison.

## Setup (VS Code)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Open Notebook
VS Code mein `sentiment_analysis.ipynb` open karo.

### Step 3: Select Interpreter
`Ctrl+Shift+P` → `Python: Select Interpreter` → apna Python choose karo

### Step 4: Run All
`Run All` button dabao — dataset automatically download hoga!

---

## Models
| Model | Key Layer | Strength |
|---|---|---|
| ANN | Dense | Fastest training |
| CNN | Conv1D | Local patterns |
| RNN | SimpleRNN | Sequence order |
| LSTM | LSTM | Long dependencies |
| GRU | GRU | Best accuracy+speed |

## Dataset
- **IMDB Movie Reviews** — built into Keras, auto-downloads (~17MB)
- 25,000 train + 25,000 test reviews
- Binary: Positive / Negative

## Output Files
After running:
- `dataset_overview.png` — data visualization
- `model_comparison.png` — all charts
- `model_comparison.csv` — results table
- `saved_models/` — all 5 trained models

## Expected Results
- Best Accuracy: ~88-90% (GRU)
- Training Time: 10-30 min (CPU) / 3-5 min (GPU)
