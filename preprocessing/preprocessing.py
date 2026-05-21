import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

class TextPreprocessor:
    def __init__(self):
        """
        Inisialisasi komponen-komponen yang diperlukan untuk text preprocessing.
        (Stopwords, Stemmer, dll)
        """
        # Download resource NLTK jika belum tersedia
        try:
            self.stop_words = set(stopwords.words('indonesian')).union(set(stopwords.words('english')))
        except LookupError:
            nltk.download('stopwords')
            nltk.download('punkt')
            self.stop_words = set(stopwords.words('indonesian')).union(set(stopwords.words('english')))

        # Stemmer Sastrawi (Indonesian)
        factory = StemmerFactory()
        self.stemmer_id = factory.create_stemmer()

        # Stemmer Porter (English)
        self.stemmer_en = PorterStemmer()

    def case_folding(self, text):
        return text.lower()

    def tokenizing(self, text):
        try:
            return word_tokenize(text)
        except LookupError:
            nltk.download('punkt')
            return word_tokenize(text)

    def stopword_removal(self, tokens):
        return [word for word in tokens if word.isalpha() and len(word) > 2 and word not in self.stop_words]

    def stemming(self, tokens):
        if not hasattr(self, 'stem_cache'):
            self.stem_cache = {}
        
        stemmed_tokens = []
        for word in tokens:
            if word in self.stem_cache:
                stemmed_tokens.append(self.stem_cache[word])
            else:
                # Karena corpus dominan bahasa Inggris, coba stem English dulu
                stem_en = self.stemmer_en.stem(word)
                if stem_en != word:
                    stemmed = stem_en
                else:
                    # Jika tidak berubah, fallback ke Sastrawi
                    stemmed = self.stemmer_id.stem(word)
                self.stem_cache[word] = stemmed
                stemmed_tokens.append(stemmed)
        return stemmed_tokens

    def preprocess_text(self, text):
        """
        Fungsi utama untuk memproses seluruh alur preprocessing.
        """
        # 1. Case Folding
        folded_text = self.case_folding(text)

        # 2. Tokenizing
        tokens = self.tokenizing(folded_text)

        # 3. Stopword Removal
        clean_tokens = self.stopword_removal(tokens)

        # 4. Stemming
        stemmed_tokens = self.stemming(clean_tokens)

        return folded_text, tokens, clean_tokens, stemmed_tokens
