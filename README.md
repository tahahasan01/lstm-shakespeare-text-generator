# 🎭 Shakespeare LSTM Text Generator

A deep learning text completion system trained exclusively on William Shakespeare's complete works. Built with PyTorch and featuring a real-time Streamlit web interface for interactive Shakespearean text prediction.

![Shakespeare LSTM](frontend.png)

## � Features

- **Bidirectional LSTM Neural Network** - 19,240 vocabulary size with sophisticated architecture
- **Real-time Word Completion** - Context-aware predictions with Shakespeare pattern recognition
- **Interactive Streamlit Interface** - User-friendly web application with live predictions
- **Hyperparameter Exploration** - Interactive dashboard for model parameter tuning
- **Domain-Specific Training** - Exclusively trained on Shakespeare's complete works
- **High Accuracy** - 62.5% accuracy on famous Shakespeare quotes

## 🎯 Perfect For

- Natural Language Processing education and research
- Shakespeare text analysis and computational literature studies
- Deep learning demonstrations and tutorials
- Classical literature pattern recognition
- Educational projects in neural networks and NLP

## 📊 Model Performance

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (optional, but recommended)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/tahahasan01/lstm-shakespeare-text-generator.git
   cd lstm-shakespeare-text-generator
   ```

2. **Create virtual environment**
   ```bash
   python -m venv lstm_env
   # Windows
   lstm_env\Scripts\activate
   # Linux/Mac
   source lstm_env/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open in browser**
   Navigate to `http://localhost:8501`

### Step 2: Setup Kaggle API (Required)

1. Go to [Kaggle Account Settings](https://www.kaggle.com/account)
2. Create API token (downloads `kaggle.json`)
3. Place in `~/.kaggle/kaggle.json` or set environment variables

### Step 3: Test Complete System

```bash
python test_model.py  # This handles everything automatically!
```

### Step 4: Launch Web Interface

```bash
# Full-featured interface
streamlit run app.py

# Or simplified interface
streamlit run app_simple.py
```

### Manual Steps (Optional)

```bash
# Process data only
python data_preprocessing.py

# Train model only
python train_and_evaluate.py
```

## 📁 Project Structure

```
├── app.py                    # Streamlit web interface
├── config.py                 # Configuration settings
├── data_preprocessing.py     # Text preprocessing utilities
├── download_data.py          # Dataset download helper
├── lstm_model.py            # LSTM model implementation
├── model_evaluation.py      # Model evaluation framework
├── train_and_evaluate.py    # Main training pipeline
├── demo.py                  # Interactive demo script
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── data/                   # Dataset directory
│   └── shakespeare-plays.zip
└── models/                 # Trained models directory
    ├── lstm_word_completion.h5
    ├── tokenizer.pkl
    └── word_mappings.pkl
```

## 🎮 Usage Examples

### Command Line Demo

```bash
python demo.py
```

### Python API

```python
from lstm_model import LSTMWordCompletionModel

# Load trained model
model = LSTMWordCompletionModel()
model.load_model()

# Get word suggestions
suggestions = model.predict_next_word("to be or not to", top_k=5)
for word, prob in suggestions:
    print(f"{word}: {prob:.3f}")
```

### Web Interface

1. **Word Completion Page**: Type partial sentences to get real-time suggestions
2. **Hyperparameter Exploration**: Test different model configurations
3. **Model Evaluation**: View comprehensive performance metrics

## ⚙️ Configuration

Edit `config.py` to customize:

- **Model Architecture**: LSTM units, embedding dimensions, dropout rates
- **Training Parameters**: Batch size, learning rate, epochs
- **Data Processing**: Sequence length, vocabulary size, train/test splits
- **Interface Settings**: Maximum suggestions, confidence thresholds

## 📊 Model Performance

The model provides:

- **Accuracy**: Top-1 and Top-K word prediction accuracy
- **Perplexity**: Language model perplexity score
- **Confidence Analysis**: Prediction confidence distributions
- **Frequency Analysis**: Performance across different word frequency ranges
- **Error Analysis**: Most common prediction mistakes

## 🔬 Hyperparameter Exploration

The system includes tools to explore:

- **LSTM Units**: 64, 128, 256, 512
- **Embedding Dimensions**: 64, 128, 256, 512
- **Dropout Rates**: 0.1, 0.2, 0.3, 0.4, 0.5
- **Learning Rates**: 0.001, 0.01, 0.1, 0.5

## 📈 Evaluation Metrics

- **Top-K Accuracy**: How often the correct word appears in top-K predictions
- **Perplexity**: Measure of model uncertainty
- **Confidence Calibration**: Relationship between confidence and accuracy
- **Word Frequency Analysis**: Performance on rare vs common words
- **Error Analysis**: Understanding model limitations

## 🛠️ Advanced Usage

### Custom Training

```python
from lstm_model import LSTMWordCompletion
from data_preprocessing import DataPreprocessor

# Custom configuration
import config
config.LSTM_UNITS = 512
config.EMBEDDING_DIM = 256

# Train with custom settings
preprocessor = DataPreprocessor()
model = LSTMWordCompletion()
# ... training code
```

### Model Evaluation

```python
from model_evaluation import ModelEvaluator

evaluator = ModelEvaluator()
results = evaluator.evaluate_comprehensive(X_test, y_test)
evaluator.plot_evaluation_results(results)
```

## 🐛 Troubleshooting

### Common Issues

1. **Dataset not found**: Ensure `shakespeare-plays.zip` is in the `data/` directory
2. **Model not found**: Train the model first using `train_and_evaluate.py --train`
3. **Memory issues**: Reduce batch size or sequence length in `config.py`
4. **Slow training**: Reduce vocabulary size or use fewer epochs

### Performance Tips

- Use GPU acceleration for faster training
- Adjust sequence length based on your text patterns
- Experiment with different embedding dimensions
- Monitor validation loss to prevent overfitting

## 📚 Technical Details

### Model Architecture

- **Embedding Layer**: Maps words to dense vectors
- **LSTM Layers**: Two-layer LSTM with dropout
- **Dense Layer**: Output layer with softmax activation
- **Regularization**: Dropout and recurrent dropout

### Data Processing

- **Tokenization**: Word-level tokenization with OOV handling
- **Sequence Creation**: Sliding window approach for training sequences
- **Vocabulary Filtering**: Remove low-frequency words
- **Padding**: Standardize sequence lengths

## 🤝 Contributing

Feel free to contribute by:

- Adding new evaluation metrics
- Implementing different model architectures
- Improving the web interface
- Adding support for other datasets

## 📄 License

This project is for educational purposes. Please ensure you have the right to use the Shakespeare dataset according to Kaggle's terms of service.
