"""
Streamlit web interface for LSTM word completion
"""

import streamlit as st
import numpy as np
import pickle
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import DataPreprocessor
import config

# Try to import PyTorch model as primary option
try:
    from pytorch_wrapper import PyTorchLSTMWordCompletion
    PYTORCH_AVAILABLE = True
    print("✅ PyTorch wrapper loaded successfully")
except ImportError as e:
    PYTORCH_AVAILABLE = False
    print(f"⚠️ PyTorch wrapper not available: {e}")

# TensorFlow support removed - using PyTorch only
TENSORFLOW_AVAILABLE = False

# Set page config
st.set_page_config(
    page_title="LSTM Word Completion",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model():
    """Load the trained LSTM model - prioritize PyTorch"""
    
    # First try PyTorch model (preferred)
    if PYTORCH_AVAILABLE:
        try:
            st.info("🔥 Loading PyTorch model...")
            pytorch_model = PyTorchLSTMWordCompletion()
            if pytorch_model.load_model():
                st.success("✅ PyTorch model loaded successfully!")
                return pytorch_model
            else:
                st.warning("⚠️ PyTorch model failed to load, trying TensorFlow...")
        except Exception as e:
            st.error(f"⚠️ PyTorch model error: {e}")
            return None
    
    st.error("""
    ❌ Failed to load PyTorch model. 
    
    **Available models:**
    - PyTorch models: `models/*.pth`
    
    **Solutions:**
    - Check that model files exist in the `models/` directory
    - Retrain the model with current environment
    - Run training scripts to create new compatible models
    """)
    return None

@st.cache_data
def load_sample_texts():
    """Load sample texts for testing"""
    sample_texts = [
        "to be or not to be",
        "all the world is a",
        "what light through yonder",
        "once upon a time",
        "in the beginning was the",
        "it was the best of times",
        "call me ishmael",
        "happy families are all alike",
        "it is a truth universally acknowledged",
        "in a hole in the ground there lived a"
    ]
    return sample_texts

def main():
    st.title("📝 LSTM Word Completion System")
    st.markdown("**Real-time word suggestions powered by LSTM neural networks**")
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Load model
    with st.spinner("Loading model..."):
        model = load_model()
    
    if model is None:
        st.stop()
    
    # Sidebar controls
    st.sidebar.subheader("Model Settings")
    max_suggestions = st.sidebar.slider(
        "Maximum Suggestions", 
        min_value=1, 
        max_value=10, 
        value=config.MAX_SUGGESTIONS,
        help="Maximum number of word suggestions to display"
    )
    
    suggestion_threshold = st.sidebar.slider(
        "Confidence Threshold", 
        min_value=0.0, 
        max_value=1.0, 
        value=config.SUGGESTION_THRESHOLD,
        step=0.01,
        help="Minimum confidence threshold for word suggestions"
    )
    
    show_probabilities = st.sidebar.checkbox(
        "Show Probabilities", 
        value=True,
        help="Display probability scores for suggestions"
    )
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("✍️ Text Input")
        
        # Text input area
        user_input = st.text_area(
            "Enter your text:",
            height=150,
            placeholder="Start typing your sentence here...",
            help="Type a partial sentence to get word suggestions"
        )
        
        # Real-time suggestions
        if user_input.strip():
            st.subheader("💡 Word Suggestions")
            
            # Get suggestions
            suggestions = model.predict_next_word(user_input, top_k=max_suggestions)
            
            if suggestions:
                # Display suggestions as buttons
                cols = st.columns(min(len(suggestions), 5))
                
                for i, (word, probability) in enumerate(suggestions):
                    if i < 5:  # Limit to 5 columns
                        with cols[i]:
                            confidence = f"{probability:.3f}" if show_probabilities else ""
                            st.button(
                                f"{word}\n{confidence}",
                                key=f"suggestion_{i}",
                                help=f"Confidence: {probability:.3f}",
                                on_click=lambda w=word: st.session_state.update({"selected_word": w})
                            )
                
                # Show all suggestions in a list
                if len(suggestions) > 5:
                    st.write("**All suggestions:**")
                    for i, (word, probability) in enumerate(suggestions):
                        confidence_text = f" (confidence: {probability:.3f})" if show_probabilities else ""
                        st.write(f"{i+1}. **{word}**{confidence_text}")
                
                # Auto-complete button
                if suggestions:
                    best_word = suggestions[0][0]
                    if st.button("🚀 Auto-complete with best suggestion"):
                        st.session_state.update({"selected_word": best_word})
            else:
                st.warning("No suggestions available. Try a different input.")
    
    with col2:
        st.subheader("📊 Model Info")
        
        # Model statistics
        vocab_size = getattr(model, 'vocab_size', 'Unknown')
        st.metric("Vocabulary Size", f"{vocab_size:,}" if isinstance(vocab_size, int) else vocab_size)
        st.metric("Sequence Length", config.SEQUENCE_LENGTH)
        st.metric("LSTM Units", config.LSTM_UNITS)
        
        # Quick actions
        st.subheader("🎯 Quick Actions")
        
        if st.button("🔄 Generate Suggestions"):
            if user_input.strip():
                with st.spinner("Generating suggestions..."):
                    suggestions = model.predict_next_word(user_input, top_k=10)
                    if suggestions:
                        generated_text = user_input
                        for word, prob in suggestions[:3]:  # Take top 3 words
                            generated_text += f" {word}"
                        st.text_area("Extended Text:", generated_text, height=100)
                    else:
                        st.warning("No suggestions available.")
            else:
                st.warning("Please enter some text first.")
        
        if st.button("📋 Clear Input"):
            st.rerun()
        
        # Sample texts
        st.subheader("📚 Sample Texts")
        sample_texts = load_sample_texts()
        
        for i, sample in enumerate(sample_texts[:5]):
            if st.button(f"📝 {sample[:30]}...", key=f"sample_{i}"):
                st.session_state.update({"sample_text": sample})
                st.rerun()
    
    # Handle word selection
    if "selected_word" in st.session_state:
        selected_word = st.session_state.selected_word
        st.success(f"Selected word: **{selected_word}**")
        # Add the word to the input
        if user_input:
            new_text = user_input + " " + selected_word
            st.text_area("Updated text:", new_text, height=150, key="updated_text")
        
        # Clear the selection
        if st.button("✅ Accept Selection"):
            st.session_state.pop("selected_word", None)
            st.rerun()
    
    # Handle sample text selection
    if "sample_text" in st.session_state:
        sample_text = st.session_state.sample_text
        st.text_area("Selected sample:", sample_text, height=150, key="sample_input")
        st.session_state.pop("sample_text", None)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "**LSTM Word Completion System** | "
        "Built with TensorFlow, Streamlit, and Shakespeare's plays dataset"
    )

def hyperparameter_exploration():
    """Hyperparameter exploration interface"""
    st.header("🔬 Hyperparameter Exploration")
    
    st.markdown("""
    This section allows you to explore how different hyperparameter settings affect the model's performance.
    """)
    
    # Load model
    model = load_model()
    if model is None:
        st.error("Model not found! Please train the model first.")
        return
    
    # Load processed data for experimentation
    preprocessor = DataPreprocessor()
    data = preprocessor.load_processed_data()
    
    if data is None:
        st.error("Processed data not found! Please run data preprocessing first.")
        return
    
    X_train, X_val = data['X_train'], data['X_val']
    y_train, y_val = data['y_train'], data['y_val']
    
    # Use smaller subset for faster experimentation
    subset_size = 1000
    X_train_sub = X_train[:subset_size]
    y_train_sub = y_train[:subset_size]
    X_val_sub = X_val[:subset_size//4]
    y_val_sub = y_val[:subset_size//4]
    
    st.subheader("🎛️ Parameter Selection")
    
    param_type = st.selectbox(
        "Choose parameter to explore:",
        ["LSTM Units", "Embedding Dimension", "Dropout Rate", "Learning Rate"]
    )
    
    if param_type == "LSTM Units":
        param_values = [64, 128, 256, 512]
        param_name = "lstm_units"
    elif param_type == "Embedding Dimension":
        param_values = [64, 128, 256, 512]
        param_name = "embedding_dim"
    elif param_type == "Dropout Rate":
        param_values = [0.1, 0.2, 0.3, 0.4, 0.5]
        param_name = "dropout_rate"
    else:  # Learning Rate
        param_values = [0.001, 0.01, 0.1, 0.5]
        param_name = "learning_rate"
    
    st.write(f"Testing values: {param_values}")
    
    if st.button("🚀 Run Experiment"):
        with st.spinner("Running hyperparameter experiment..."):
            results = model.hyperparameter_experiment(
                param_name, param_values, 
                X_train_sub, y_train_sub, 
                X_val_sub, y_val_sub
            )
        
        # Display results
        st.subheader("📈 Results")
        
        # Create results DataFrame
        import pandas as pd
        df_results = pd.DataFrame(results)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Results Table:**")
            st.dataframe(df_results.round(4))
        
        with col2:
            # Plot results
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
            
            # Accuracy plot
            ax1.plot(df_results['parameter_value'], df_results['val_accuracy'], 'o-')
            ax1.set_title(f'Validation Accuracy vs {param_type}')
            ax1.set_xlabel(param_type)
            ax1.set_ylabel('Validation Accuracy')
            ax1.grid(True)
            
            # Loss plot
            ax2.plot(df_results['parameter_value'], df_results['val_loss'], 'o-', color='red')
            ax2.set_title(f'Validation Loss vs {param_type}')
            ax2.set_xlabel(param_type)
            ax2.set_ylabel('Validation Loss')
            ax2.grid(True)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        # Best parameter
        best_idx = df_results['val_accuracy'].idxmax()
        best_param = df_results.iloc[best_idx]
        
        st.success(f"**Best {param_type}:** {best_param['param_value']} "
                  f"(Accuracy: {best_param['val_accuracy']:.4f})")

def model_evaluation():
    """Enhanced model evaluation interface"""
    st.header("📊 Model Evaluation")
    
    # Load model
    model = load_model()
    if model is None:
        st.error("Model not found! Please train the model first.")
        return
    
    # Load test data
    preprocessor = DataPreprocessor()
    data = preprocessor.load_processed_data()
    
    if data is None:
        st.error("Processed data not found!")
        return
    
    X_test, y_test = data['X_test'], data['y_test']
    
    # Use subset for faster evaluation
    subset_size = min(1000, len(X_test))
    X_test_sub = X_test[:subset_size]
    y_test_sub = y_test[:subset_size]
    
    st.subheader("🎯 Comprehensive Performance Metrics")
    
    # Run comprehensive evaluation
    if st.button("🚀 Run Comprehensive Evaluation"):
        with st.spinner("Running comprehensive evaluation..."):
            # Sample texts for qualitative evaluation
            sample_texts = [
                "to be or not to be",
                "all the world is a",
                "what light through yonder",
                "now is the winter of our",
                "friends romans countrymen lend me"
            ]
            
            if hasattr(model, 'comprehensive_evaluation'):
                results = model.comprehensive_evaluation(X_test_sub, y_test_sub, sample_texts)
            else:
                # Fallback for TensorFlow models
                st.warning("Using basic evaluation for TensorFlow model")
                predictions = model.model.predict(X_test_sub)
                predicted_classes = np.argmax(predictions, axis=1)
                accuracy = np.mean(predicted_classes == y_test_sub)
                perplexity = np.exp(-np.mean(np.log(predictions[np.arange(len(y_test_sub)), y_test_sub] + 1e-8)))
                
                results = {
                    'accuracy': accuracy,
                    'perplexity': perplexity,
                    'total_samples': len(y_test_sub),
                    'probabilities': predictions,
                    'predicted_classes': predicted_classes
                }
        
        # Display results
        if 'error' not in results:
            # Basic metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("🎯 Accuracy", f"{results['accuracy']:.4f}")
            
            with col2:
                if 'top_5_accuracy' in results:
                    st.metric("🔝 Top-5 Accuracy", f"{results['top_5_accuracy']:.4f}")
                else:
                    st.metric("📊 Perplexity", f"{results.get('perplexity', 0):.2f}")
            
            with col3:
                if 'mean_confidence' in results:
                    st.metric("💪 Mean Confidence", f"{results['mean_confidence']:.4f}")
                else:
                    st.metric("📈 Samples", f"{results['total_samples']:,}")
            
            with col4:
                if 'vocab_coverage' in results:
                    st.metric("📚 Vocab Coverage", f"{results['vocab_coverage']:.4f}")
                else:
                    st.metric("� Unique Preds", f"{len(set(results['predicted_classes'])):,}")
            
            # Advanced metrics (PyTorch only)
            if 'mean_entropy' in results:
                st.subheader("🔬 Advanced Metrics")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("🌀 Mean Entropy", f"{results['mean_entropy']:.4f}")
                with col2:
                    st.metric("📏 Confidence Std", f"{results['confidence_std']:.4f}")
                with col3:
                    st.metric("🎨 Perplexity", f"{results.get('perplexity', 0):.2f}")
            
            # Qualitative results
            if 'qualitative' in results:
                st.subheader("🎭 Qualitative Analysis")
                
                qual = results['qualitative']
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("🧠 Avg Coherence", f"{qual.get('avg_coherence_scores', 0):.3f}")
                with col2:
                    st.metric("💫 Avg Fluency", f"{qual.get('avg_fluency_scores', 0):.3f}")
                with col3:
                    st.metric("🎨 Avg Diversity", f"{qual.get('avg_diversity_scores', 0):.3f}")
                with col4:
                    st.metric("🎭 Shakespeare Style", f"{qual.get('avg_shakespeare_similarity', 0):.3f}")
            
            # Visualizations
            st.subheader("📈 Distribution Analysis")
            
            if 'confidence_scores' in results and 'entropy_scores' in results:
                col1, col2 = st.columns(2)
                
                with col1:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.hist(results['confidence_scores'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
                    ax.set_title('Distribution of Prediction Confidence')
                    ax.set_xlabel('Maximum Probability')
                    ax.set_ylabel('Frequency')
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
                
                with col2:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.hist(results['entropy_scores'], bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
                    ax.set_title('Distribution of Prediction Entropy')
                    ax.set_xlabel('Entropy (Uncertainty)')
                    ax.set_ylabel('Frequency')
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
            
            # Sample predictions analysis
            st.subheader("🔍 Sample Predictions Analysis")
            
            if st.button("🎲 Generate Sample Analysis"):
                # Test model on sample inputs
                test_phrases = [
                    "to be or not to",
                    "all the world is",
                    "what light through",
                    "now is the winter",
                    "friends romans countrymen"
                ]
                
                for phrase in test_phrases:
                    predictions = model.predict_next_words(phrase, 5)
                    if predictions:
                        st.write(f"**Input:** `{phrase}`")
                        pred_text = " | ".join([f"{pred['word']} ({pred['confidence']:.3f})" for pred in predictions])
                        st.write(f"**Predictions:** {pred_text}")
                        st.write("---")
        else:
            st.error(f"Evaluation error: {results['error']}")
    
    # Additional evaluation tools
    st.subheader("🛠️ Interactive Evaluation Tools")
    
    custom_text = st.text_input("Test custom phrase:", "enter your text here")
    num_predictions = st.slider("Number of predictions:", 1, 20, 5)
    
    if st.button("🎯 Test Custom Phrase"):
        predictions = model.predict_next_words(custom_text, num_predictions)
        if predictions:
            st.write("**Predictions:**")
            for i, pred in enumerate(predictions, 1):
                confidence_bar = "█" * int(pred['confidence'] * 50)
                st.write(f"{i}. **{pred['word']}** - {pred['confidence']:.4f} {confidence_bar}")
        else:
            st.warning("No predictions generated. Please check your input.")

# Navigation
st.sidebar.title("🧭 Navigation")

page = st.sidebar.selectbox(
    "Choose a page:",
    ["🏠 Word Completion", "🔬 Hyperparameter Exploration", "📊 Model Evaluation"]
)

if page == "🏠 Word Completion":
    main()
elif page == "🔬 Hyperparameter Exploration":
    hyperparameter_exploration()
elif page == "📊 Model Evaluation":
    model_evaluation()
