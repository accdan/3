import math
import numpy as np

class FeatureExtractor:
    def __init__(self):
        """
        Inisialisasi Feature Extractor
        """
        pass

    def get_vocabulary(self, corpus):
        vocab = set()
        for doc in corpus:
            for word in doc.split():
                vocab.add(word)
        return sorted(list(vocab))

    def extract_tfidf(self, corpus):
        """
        Melakukan ekstraksi fitur menggunakan TF-IDF.
        Menggunakan formula:
        TF = (kemunculan term di dokumen) / (total term di dokumen)
        IDF = ln(Total Dokumen / Document Frequency)
        """
        vocab = self.get_vocabulary(corpus)
        N = len(corpus)
        
        # Hitung Document Frequency (DF)
        df = {word: 0 for word in vocab}
        for doc in corpus:
            words = set(doc.split()) # unique words in the doc
            for word in words:
                if word in vocab:
                    df[word] += 1
                    
        # Hitung IDF = ln(N / DF)
        idf = {word: math.log(N / df[word]) for word in vocab}
        
        # Hitung TF-IDF
        X = np.zeros((len(corpus), len(vocab)), dtype=float)
        for i, doc in enumerate(corpus):
            words = doc.split()
            doc_len = len(words)
            if doc_len > 0:
                for word in set(words):
                    if word in vocab:
                        tf = words.count(word) / doc_len
                        X[i, vocab.index(word)] = tf * idf[word]
                        
        return X, np.array(vocab), idf

    def extract_bow(self, corpus):
        """
        Melakukan ekstraksi fitur menggunakan Bag of Words (BoW).
        """
        vocab = self.get_vocabulary(corpus)
        X = np.zeros((len(corpus), len(vocab)), dtype=int)
        for i, doc in enumerate(corpus):
            words = doc.split()
            for word in words:
                if word in vocab:
                    X[i, vocab.index(word)] += 1
        return X, np.array(vocab)

    def transform_bow(self, query, vocab):
        """
        Transform a query into BoW vector based on existing vocabulary.
        """
        x = np.zeros((1, len(vocab)), dtype=int)
        vocab_list = list(vocab)
        for word in query.split():
            if word in vocab_list:
                x[0, vocab_list.index(word)] += 1
        return x

    def transform_tfidf(self, query, vocab, idf):
        """
        Transform a query into TF-IDF vector based on existing vocabulary and IDF values.
        """
        x = np.zeros((1, len(vocab)), dtype=float)
        vocab_list = list(vocab)
        words = query.split()
        doc_len = len(words)
        if doc_len > 0:
            for word in set(words):
                if word in vocab_list:
                    tf = words.count(word) / doc_len
                    x[0, vocab_list.index(word)] = tf * idf[word]
        return x


class ManualWord2VecSkipGram:
    def __init__(self, vector_size=20, window_size=2, epochs=30, learning_rate=0.05, seed=42):
        """
        Inisialisasi Model Word2Vec Skip-Gram Manual
        """
        self.vector_size = vector_size
        self.window_size = window_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.seed = seed
        self.vocab = []
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.W_in = None
        self.W_out = None

    def build_vocab(self, tokenized_corpus):
        unique_words = set()
        for tokens in tokenized_corpus:
            for token in tokens:
                unique_words.add(token)
        self.vocab = sorted(list(unique_words))
        self.word_to_idx = {word: i for i, word in enumerate(self.vocab)}
        self.idx_to_word = {i: word for i, word in enumerate(self.vocab)}
        return len(self.vocab)

    def generate_pairs(self, tokenized_corpus):
        pairs = []
        for tokens in tokenized_corpus:
            for i, target_word in enumerate(tokens):
                if target_word not in self.word_to_idx:
                    continue
                target_idx = self.word_to_idx[target_word]
                
                # Menentukan batas jendela (context window)
                start = max(0, i - self.window_size)
                end = min(len(tokens), i + self.window_size + 1)
                
                for j in range(start, end):
                    if i != j:
                        context_word = tokens[j]
                        if context_word in self.word_to_idx:
                            context_idx = self.word_to_idx[context_word]
                            # Target adalah kata input, Context adalah kata output
                            pairs.append((target_idx, context_idx))
        return pairs

    def softmax(self, x):
        e_x = np.exp(x - np.max(x))
        return e_x / (e_x.sum(axis=0) + 1e-15)

    def fit(self, tokenized_corpus, save_pairs_path="x_train_y_train.txt"):
        vocab_size = self.build_vocab(tokenized_corpus)
        if vocab_size == 0:
            print("[WARNING] Korpus kosong. Pelatihan dibatalkan.")
            return
        
        pairs = self.generate_pairs(tokenized_corpus)
        if not pairs:
            print("[WARNING] Tidak ada pasangan target-context yang terbentuk.")
            return

        # Simpan pemetaan x_train dan y_train
        if save_pairs_path:
            self.save_training_data(pairs, save_pairs_path)
            print(f"[INFO] Pemetaan x_train dan y_train berhasil disimpan ke '{save_pairs_path}'")

        # Inisialisasi bobot (matriks representasi) secara acak
        np.random.seed(self.seed)
        self.W_in = np.random.uniform(-0.5 / self.vector_size, 0.5 / self.vector_size, (vocab_size, self.vector_size))
        self.W_out = np.random.uniform(-0.5 / self.vector_size, 0.5 / self.vector_size, (self.vector_size, vocab_size))

        print(f"\n[INFO] Mulai pelatihan Word2Vec Skip-Gram manual (tanpa library)...")
        print(f"       Ukuran Vocabulary : {vocab_size} kata")
        print(f"       Dimensi Vektor    : {self.vector_size}")
        print(f"       Jumlah Pasangan   : {len(pairs)} pasangan kata")
        print(f"       Epochs            : {self.epochs}")
        print(f"       Learning Rate     : {self.learning_rate}")
        print("-" * 60)

        for epoch in range(self.epochs):
            loss = 0.0
            # Acak urutan pasangan data setiap epoch (SGD)
            indices = np.arange(len(pairs))
            np.random.shuffle(indices)
            
            for idx in indices:
                target, context = pairs[idx]
                
                # Forward Pass
                # h = vektor input untuk target word
                h = self.W_in[target]
                # u = logits untuk output words
                u = np.dot(h, self.W_out)
                # y_pred = probabilitas softmax untuk setiap kata di vocabulary
                y_pred = self.softmax(u)
                
                # Hitung Cross-Entropy Loss
                loss += -np.log(max(y_pred[context], 1e-15))
                
                # Backward Pass (hitung error gradient)
                error = y_pred.copy()
                error[context] -= 1.0  # error = y_pred - t (one-hot target)
                
                # Hitung Gradients
                dW_out = np.outer(h, error)
                dW_in = np.dot(self.W_out, error)
                
                # Update weights
                self.W_out -= self.learning_rate * dW_out
                self.W_in[target] -= self.learning_rate * dW_in
            
            epoch_loss = loss / len(pairs)
            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == self.epochs - 1:
                print(f"Epoch {epoch+1:3d}/{self.epochs} - Loss: {epoch_loss:.6f}")
        
        print(f"[INFO] Pelatihan Word2Vec manual selesai!\n")

    def save_training_data(self, pairs, filepath):
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("PEMETAAN TRAINING DATA (x_train -> y_train) WORD2VEC SKIP-GRAM MANUAL\n")
            f.write("======================================================================\n")
            f.write(f"Total Pasangan (Training Pairs): {len(pairs)}\n")
            f.write(f"Ukuran Kosa Kata (Vocabulary Size): {len(self.vocab)}\n")
            f.write(f"Window Size: {self.window_size}\n\n")
            f.write(f"{'No.':<8} | {'x_train (Target Word)':<25} | {'y_train (Context Word)':<25} | {'x_idx':<6} -> {'y_idx':<6}\n")
            f.write("-" * 85 + "\n")
            for idx, (target, context) in enumerate(pairs):
                target_word = self.idx_to_word[target]
                context_word = self.idx_to_word[context]
                f.write(f"{idx+1:<8} | {target_word:<25} | {context_word:<25} | {target:<6} -> {context:<6}\n")

    def get_word_vector(self, word):
        if word in self.word_to_idx:
            idx = self.word_to_idx[word]
            return self.W_in[idx]
        else:
            return np.zeros(self.vector_size)

    def get_document_vector(self, tokens):
        vectors = []
        for word in tokens:
            if word in self.word_to_idx:
                vectors.append(self.get_word_vector(word))
        if not vectors:
            return np.zeros(self.vector_size)
        return np.mean(vectors, axis=0)

    def transform(self, tokenized_corpus):
        X = np.zeros((len(tokenized_corpus), self.vector_size))
        for i, tokens in enumerate(tokenized_corpus):
            X[i] = self.get_document_vector(tokens)
        return X
