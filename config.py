"""
Configuration settings for the LSTM word completion model
"""

# Model hyperparameters - Optimized for better predictions
SEQUENCE_LENGTH = 50  # Length of input sequences (matches pre-trained model)
EMBEDDING_DIM = 128   # Dimension of word embeddings
LSTM_UNITS = 128      # Number of LSTM units (reduced for stability)
DROPOUT_RATE = 0.2    # Dropout rate for regularization (reduced for better learning)
LEARNING_RATE = 0.001 # Learning rate for optimizer
BATCH_SIZE = 64       # Batch size for training
EPOCHS = 30           # Number of training epochs

# CPU Optimization Settings
USE_MIXED_PRECISION = False  # Disable for CPU
ENABLE_XLA = True  # Enable XLA compilation for CPU
NUM_PARALLEL_CALLS = 4  # For data preprocessing

# Data preprocessing
MIN_WORD_FREQUENCY = 10  # Minimum word frequency to include in vocabulary (increased to reduce vocab size)
TRAIN_SPLIT = 0.8       # Fraction of data for training
VAL_SPLIT = 0.1         # Fraction of data for validation
TEST_SPLIT = 0.1        # Fraction of data for testing

# File paths
DATA_DIR = "data"
MODEL_DIR = "models"
DATASET_PATH = "data/shakespeare-plays.zip"
PROCESSED_DATA_PATH = "data/processed_data.pkl"
TOKENIZER_PATH = "models/tokenizer_compatible.pkl"
MODEL_PATH = "models/lstm_word_completion_compatible.h5"

# Interface settings
MAX_SUGGESTIONS = 5     # Maximum number of word suggestions
SUGGESTION_THRESHOLD = 0.005  # Minimum probability threshold for suggestions (lowered for better coverage)
