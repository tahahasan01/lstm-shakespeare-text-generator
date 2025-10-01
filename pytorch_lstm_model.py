import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

import config
from simple_tokenizer import SimpleTokenizer

class PyTorchLSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, lstm_units=128, dropout_rate=0.2):
        super(PyTorchLSTMModel, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Bidirectional LSTM layers
        self.lstm1 = nn.LSTM(embedding_dim, lstm_units, batch_first=True, bidirectional=True)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.lstm2 = nn.LSTM(lstm_units * 2, lstm_units // 2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Dense layers
        self.fc1 = nn.Linear(lstm_units // 2, lstm_units // 2)
        self.dropout3 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(lstm_units // 2, vocab_size)
        
        self.relu = nn.ReLU()
        self.softmax = nn.LogSoftmax(dim=1)
        
    def forward(self, x):
        # Embedding
        embedded = self.embedding(x)
        
        # First LSTM layer (bidirectional)
        lstm_out1, _ = self.lstm1(embedded)
        lstm_out1 = self.dropout1(lstm_out1)
        
        # Second LSTM layer
        lstm_out2, (hidden, _) = self.lstm2(lstm_out1)
        lstm_out2 = self.dropout2(hidden[-1])  # Take last hidden state
        
        # Dense layers
        out = self.relu(self.fc1(lstm_out2))
        out = self.dropout3(out)
        out = self.fc2(out)
        
        return self.softmax(out)

class PyTorchTrainer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        self.vocab_size = None
        
        print(f"🚀 Initializing PyTorch trainer on {self.device}")
        if torch.cuda.is_available():
            print(f"💪 GPU: {torch.cuda.get_device_name(0)}")
            print(f"🔥 CUDA Version: {torch.version.cuda}")
            print(f"📊 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
    def load_preprocessed_data(self):
        """Load preprocessed data from TensorFlow format and convert to PyTorch"""
        if not os.path.exists(config.PROCESSED_DATA_PATH):
            raise FileNotFoundError("Preprocessed data not found, please run preprocessing first.")

        with open(config.PROCESSED_DATA_PATH, "rb") as f:
            data = pickle.load(f)

        self.tokenizer = data["tokenizer"]
        self.vocab_size = data["vocab_size"]
        
        # Get pre-split data
        X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
        y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
        
        # Convert to PyTorch tensors
        X_train = torch.LongTensor(X_train)
        X_val = torch.LongTensor(X_val)
        X_test = torch.LongTensor(X_test)
        y_train = torch.LongTensor(y_train)
        y_val = torch.LongTensor(y_val)
        y_test = torch.LongTensor(y_test)
        
        return X_train, y_train, X_val, y_val, X_test, y_test

    def create_data_loaders(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """Create PyTorch data loaders"""
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        test_dataset = TensorDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE)
        test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE)
        
        return train_loader, val_loader, test_loader
    
    def build_model(self):
        """Build PyTorch LSTM model"""
        self.model = PyTorchLSTMModel(
            vocab_size=self.vocab_size,
            embedding_dim=config.EMBEDDING_DIM,
            lstm_units=config.LSTM_UNITS,
            dropout_rate=config.DROPOUT_RATE
        ).to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"🏗️  Model Architecture:")
        print(f"   - Vocabulary size: {self.vocab_size:,}")
        print(f"   - Embedding dim: {config.EMBEDDING_DIM}")
        print(f"   - LSTM units: {config.LSTM_UNITS}")
        print(f"   - Dropout rate: {config.DROPOUT_RATE}")
        print(f"   - Total parameters: {total_params:,}")
        print(f"   - Trainable parameters: {trainable_params:,}")
        
        return self.model
    
    def train_model(self):
        """Train the PyTorch model with GPU acceleration"""
        # Load data
        X_train, y_train, X_val, y_val, X_test, y_test = self.load_preprocessed_data()
        train_loader, val_loader, test_loader = self.create_data_loaders(
            X_train, y_train, X_val, y_val, X_test, y_test
        )
        
        # Build model
        self.build_model()
        
        # Define loss and optimizer
        criterion = nn.NLLLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=4, factor=0.5, verbose=True)
        
        print(f"🏃 Starting training:")
        print(f"   - Device: {self.device}")
        print(f"   - Batch size: {config.BATCH_SIZE}")
        print(f"   - Epochs: {config.EPOCHS}")
        print(f"   - Learning rate: {config.LEARNING_RATE}")
        print(f"   - Training samples: {len(X_train):,}")
        print(f"   - Validation samples: {len(X_val):,}")
        
        # Training loop
        train_losses = []
        val_losses = []
        val_accuracies = []
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(config.EPOCHS):
            # Training phase
            self.model.train()
            train_loss = 0.0
            num_batches = 0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # Gradient clipping to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                train_loss += loss.item()
                num_batches += 1
            
            avg_train_loss = train_loss / num_batches
            train_losses.append(avg_train_loss)
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    # Calculate accuracy
                    _, predicted = torch.max(outputs.data, 1)
                    total += batch_y.size(0)
                    correct += (predicted == batch_y).sum().item()
            
            avg_val_loss = val_loss / len(val_loader)
            val_accuracy = 100 * correct / total
            val_losses.append(avg_val_loss)
            val_accuracies.append(val_accuracy)
            
            print(f"Epoch {epoch+1:2d}/{config.EPOCHS} | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | "
                  f"Val Acc: {val_accuracy:.2f}% | "
                  f"GPU Mem: {torch.cuda.memory_allocated(0)/1024**2:.1f}MB")
            
            # Learning rate scheduling
            scheduler.step(avg_val_loss)
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'vocab_size': self.vocab_size,
                    'tokenizer': self.tokenizer
                }, config.MODEL_PATH.replace('.h5', '_pytorch.pth'))
                print(f"💾 New best model saved!")
            else:
                patience_counter += 1
                if patience_counter >= 7:
                    print(f"🛑 Early stopping triggered after {epoch+1} epochs")
                    break
        
        # Test evaluation
        print("\n🧪 Evaluating on test set...")
        self.evaluate_model(test_loader)
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies
        }
    
    def evaluate_model(self, test_loader=None):
        """Evaluate model on test set"""
        if test_loader is None:
            _, _, _, _, X_test, y_test = self.load_preprocessed_data()
            _, _, test_loader = self.create_data_loaders(None, None, None, None, X_test, y_test)
        
        self.model.eval()
        correct = 0
        total = 0
        test_loss = 0.0
        criterion = nn.NLLLoss()
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                test_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
        
        test_accuracy = 100 * correct / total
        avg_test_loss = test_loss / len(test_loader)
        
        print(f"🎯 Test Results:")
        print(f"   - Test Loss: {avg_test_loss:.4f}")
        print(f"   - Test Accuracy: {test_accuracy:.2f}%")
        
        return avg_test_loss, test_accuracy

if __name__ == "__main__":
    trainer = PyTorchTrainer()
    history = trainer.train_model()