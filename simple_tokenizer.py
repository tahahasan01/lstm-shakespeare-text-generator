"""
Simple tokenizer class for text processing
"""

class SimpleTokenizer:
    def __init__(self):
        self.word_to_index = {}
        self.index_to_word = {}
        self.vocab_size = 0
    
    def fit_on_texts(self, texts):
        """Build vocabulary from texts"""
        word_counts = {}
        
        for text in texts:
            words = text.lower().split()
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
        
        # Sort words by frequency
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Build mappings
        self.word_to_index = {'<PAD>': 0, '<UNK>': 1}
        self.index_to_word = {0: '<PAD>', 1: '<UNK>'}
        
        for i, (word, count) in enumerate(sorted_words):
            idx = i + 2
            self.word_to_index[word] = idx
            self.index_to_word[idx] = word
        
        self.vocab_size = len(self.word_to_index)
    
    def texts_to_sequences(self, texts):
        """Convert texts to sequences of indices"""
        sequences = []
        for text in texts:
            words = text.lower().split()
            sequence = [self.word_to_index.get(word, 1) for word in words]  # 1 for <UNK>
            sequences.append(sequence)
        return sequences
    
    def sequences_to_texts(self, sequences):
        """Convert sequences back to texts"""
        texts = []
        for sequence in sequences:
            words = [self.index_to_word.get(idx, '<UNK>') for idx in sequence]
            text = ' '.join(words)
            texts.append(text)
        return texts
    
    def word_index(self):
        """Return word to index mapping"""
        return self.word_to_index