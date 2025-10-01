"""
Data preprocessing utilities for Shakespeare plays dataset
"""

import pandas as pd
import numpy as np
import pickle
import re
import zipfile
import os
from collections import Counter
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import kagglehub
import config

class DataPreprocessor:
    def __init__(self):
        self.tokenizer = None
        self.vocab_size = 0
        self.sequences = None
        self.word_to_index = {}
        self.index_to_word = {}
        
    def download_and_extract_data(self):
        """Download and extract Shakespeare plays dataset using Kaggle Hub"""
        try:
            print("📥 Downloading Shakespeare plays dataset using Kaggle Hub...")
            
            # Download the dataset using Kaggle Hub
            dataset_path = kagglehub.dataset_download("kingburrito666/shakespeare-plays")
            print(f"✅ Dataset downloaded to: {dataset_path}")
            
            # Create data directory if it doesn't exist
            os.makedirs(config.DATA_DIR, exist_ok=True)
            
            return True
            
        except Exception as e:
            print(f"❌ Error downloading dataset: {e}")
            print("Please ensure you have Kaggle API credentials set up.")
            return False
    
    def load_data(self):
        """Load Shakespeare plays data"""
        try:
            # Download the dataset using Kaggle Hub
            dataset_path = kagglehub.dataset_download("kingburrito666/shakespeare-plays")
            print(f"Dataset path: {dataset_path}")
            
            # Look for CSV files in the downloaded dataset
            csv_files = []
            for root, dirs, files in os.walk(dataset_path):
                for file in files:
                    if file.endswith('.csv'):
                        csv_files.append(os.path.join(root, file))
            
            if not csv_files:
                print("No CSV files found in the dataset")
                return None
                
            print(f"Found {len(csv_files)} CSV files:")
            for csv_file in csv_files:
                print(f"  - {csv_file}")
                
            # Load the main CSV file (usually the largest one or the first one)
            main_csv = csv_files[0]  # Use the first CSV file found
            df = pd.read_csv(main_csv)
            print(f"Loaded data with shape: {df.shape}")
            print(f"Columns: {df.columns.tolist()}")
            
            # Show a sample of the data
            print("\nSample data:")
            print(df.head())
            
            return df
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def clean_text(self, text):
        """Clean and preprocess text"""
        if pd.isna(text):
            return ""
            
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\'\"\-]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def prepare_training_data(self, df):
        """Prepare training data from the dataframe"""
        # Combine all text columns
        all_text = ""
        
        # Try to identify text columns
        text_columns = []
        for col in df.columns:
            if df[col].dtype == 'object':  # String columns
                sample_text = str(df[col].iloc[0]) if len(df) > 0 else ""
                if len(sample_text) > 50:  # Likely to contain actual text
                    text_columns.append(col)
        
        print(f"Found text columns: {text_columns}")
        
        if not text_columns:
            print("No suitable text columns found. Using all object columns...")
            text_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        # Combine text from all identified columns
        for col in text_columns:
            if col in df.columns:
                column_text = df[col].dropna().astype(str)
                all_text += " ".join(column_text) + " "
        
        # Clean the combined text
        cleaned_text = self.clean_text(all_text)
        
        if len(cleaned_text) < 1000:
            print("Warning: Very short text corpus. Model may not train well.")
        
        print(f"Total text length: {len(cleaned_text)} characters")
        
        return cleaned_text
    
    def create_sequences(self, text):
        """Create sequences for training"""
        # Tokenize the text
        words = text.split()
        
        # Filter out very short words and create vocabulary
        word_counts = Counter(words)
        filtered_words = [word for word in words if word_counts[word] >= config.MIN_WORD_FREQUENCY]
        
        print(f"Original vocabulary size: {len(word_counts)}")
        print(f"Filtered vocabulary size: {len(set(filtered_words))}")
        
        # Create tokenizer with vocabulary limit
        self.tokenizer = Tokenizer(
            num_words=5000,  # Limit vocabulary to top 5000 words
            filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
            lower=True,
            split=' ',
            char_level=False,
            oov_token='<OOV>'
        )
        
        self.tokenizer.fit_on_texts([' '.join(filtered_words)])
        self.vocab_size = len(self.tokenizer.word_index) + 1
        
        # Create sequences
        token_sequences = self.tokenizer.texts_to_sequences([filtered_words])[0]
        
        # Create sliding window sequences for training
        sequences = []
        for i in range(len(token_sequences) - config.SEQUENCE_LENGTH):
            sequences.append(token_sequences[i:i + config.SEQUENCE_LENGTH + 1])
        
        # Create input-output pairs
        X, y = [], []
        for seq in sequences:
            X.append(seq[:-1])  # All but last token
            y.append(seq[-1])   # Last token as target
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Created {len(X)} sequences")
        print(f"Vocabulary size: {self.vocab_size}")
        
        return X, y, sequences
    
    def split_data(self, X, y):
        """Split data into train, validation, and test sets"""
        # First split: train vs temp (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(config.VAL_SPLIT + config.TEST_SPLIT), 
            random_state=42, stratify=None
        )
        
        # Second split: val vs test
        val_size = config.VAL_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(1 - val_size), 
            random_state=42, stratify=None
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Validation set: {X_val.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def process_data(self):
        """Main data processing pipeline"""
        print("Starting data preprocessing...")
        
        # Download and extract data
        if not self.download_and_extract_data():
            return None
        
        # Load data
        df = self.load_data()
        if df is None:
            return None
        
        # Prepare training data
        text = self.prepare_training_data(df)
        
        # Create sequences
        X, y, sequences = self.create_sequences(text)
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X, y)
        
        # Create word mappings
        self.word_to_index = self.tokenizer.word_index
        self.index_to_word = {i: word for word, i in self.word_to_index.items()}
        
        # Save processed data
        os.makedirs(config.MODEL_DIR, exist_ok=True)
        
        processed_data = {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'vocab_size': self.vocab_size,
            'word_to_index': self.word_to_index,
            'index_to_word': self.index_to_word,
            'tokenizer': self.tokenizer,
            'sequences': sequences
        }
        
        with open(config.PROCESSED_DATA_PATH, 'wb') as f:
            pickle.dump(processed_data, f)
        
        # Save tokenizer
        with open(config.TOKENIZER_PATH, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        
        print("Data preprocessing completed!")
        return processed_data
    
    def load_processed_data(self):
        """Load previously processed data"""
        if os.path.exists(config.PROCESSED_DATA_PATH):
            with open(config.PROCESSED_DATA_PATH, 'rb') as f:
                processed_data = pickle.load(f)
            
            # Load tokenizer from processed data or separate file
            if 'tokenizer' in processed_data:
                self.tokenizer = processed_data['tokenizer']
                # Extract word mappings from tokenizer object
                if hasattr(self.tokenizer, 'word_to_index'):
                    self.word_to_index = self.tokenizer.word_to_index
                    self.index_to_word = self.tokenizer.index_to_word
                elif hasattr(self.tokenizer, 'word_index'):
                    self.word_to_index = self.tokenizer.word_index
                    self.index_to_word = {v: k for k, v in self.tokenizer.word_index.items()}
                else:
                    # Fallback: try to load from separate tokenizer file
                    self._load_tokenizer_fallback()
            elif os.path.exists(config.TOKENIZER_PATH):
                self._load_tokenizer_fallback()
            
            self.vocab_size = processed_data['vocab_size']
            
            # Ensure word mappings are available
            if not hasattr(self, 'word_to_index') or not hasattr(self, 'index_to_word'):
                self._create_word_mappings_from_tokenizer()
            
            return processed_data
        
        return None
    
    def _load_tokenizer_fallback(self):
        """Load tokenizer from separate file"""
        try:
            with open(config.TOKENIZER_PATH, 'rb') as f:
                tokenizer_data = pickle.load(f)
            
            if isinstance(tokenizer_data, dict):
                self.word_to_index = tokenizer_data.get('word_to_index', {})
                self.index_to_word = tokenizer_data.get('index_to_word', {})
                if 'tokenizer' in tokenizer_data:
                    self.tokenizer = tokenizer_data['tokenizer']
            else:
                self.tokenizer = tokenizer_data
                if hasattr(self.tokenizer, 'word_to_index'):
                    self.word_to_index = self.tokenizer.word_to_index
                    self.index_to_word = self.tokenizer.index_to_word
        except Exception as e:
            print(f"Warning: Could not load tokenizer: {e}")
    
    def _create_word_mappings_from_tokenizer(self):
        """Create word mappings if they don't exist"""
        if hasattr(self, 'tokenizer'):
            if hasattr(self.tokenizer, 'word_to_index'):
                self.word_to_index = self.tokenizer.word_to_index
                self.index_to_word = self.tokenizer.index_to_word
            elif hasattr(self.tokenizer, 'word_index'):
                self.word_to_index = self.tokenizer.word_index
                self.index_to_word = {v: k for k, v in self.tokenizer.word_index.items()}
            else:
                # Create basic mappings
                self.word_to_index = {'<PAD>': 0, '<UNK>': 1}
                self.index_to_word = {0: '<PAD>', 1: '<UNK>'}
        else:
            # Create basic mappings
            self.word_to_index = {'<PAD>': 0, '<UNK>': 1}
            self.index_to_word = {0: '<PAD>', 1: '<UNK>'}

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    data = preprocessor.process_data()
    
    if data:
        print("Data preprocessing successful!")
    else:
        print("Data preprocessing failed!")
