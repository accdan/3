import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import pickle
from preprocessing.loader import DatasetLoader
from preprocessing.preprocessing import TextPreprocessor
from preprocessing.ekstraksi import ManualWord2VecSkipGram

def print_header(title):
    print("\n" + "=" * 80)
    print(f" {title.center(78)} ")
    print("=" * 80)

def main():
    print_header("PROSES EKSTRAKSI DATA LATIH WORD2VEC SKIP-GRAM MANUAL")
    print("[INFO] Memulai inisialisasi...")
    
    # 1. Load Dataset
    loader = DatasetLoader(".")
    docs = loader.load_documents()
    if not docs:
        print("[ERROR] Dataset kosong atau tidak ditemukan. Pastikan 'manhwa_data.json' berada di folder yang sama.")
        return
    
    print(f"[INFO] Berhasil memuat {len(docs)} dokumen manhwa.")

    # 2. Preprocessing & Caching
    CACHE_FILE = "corpus_cache.pkl"
    doc_ids = []
    all_stemmed_docs_tokens = []
    
    preprocessor = TextPreprocessor()
    
    if os.path.exists(CACHE_FILE):
        print("[INFO] Memuat preprocessed corpus dari cache lokal (corpus_cache.pkl)...")
        with open(CACHE_FILE, "rb") as f:
            cache_data = pickle.load(f)
            doc_ids = cache_data["doc_ids"]
            
            # Mendapatkan list tokens
            if "all_stemmed_docs_tokens" in cache_data:
                all_stemmed_docs_tokens = cache_data["all_stemmed_docs_tokens"]
            elif "all_stemmed_docs_str" in cache_data:
                all_stemmed_docs_tokens = [s.split() for s in cache_data["all_stemmed_docs_str"]]
    else:
        print("[INFO] Melakukan preprocessing teks (Synopsis only)...")
        for doc_id, doc_data in docs.items():
            synopsis = doc_data.get("synopsis", "")
            synopsis_str = synopsis if synopsis else ""
            
            # Hanya menggunakan Synopsis sebagai sumber data
            raw_text = synopsis_str
            
            _, _, _, stemmed_tokens = preprocessor.preprocess_text(raw_text)
            
            doc_ids.append(doc_id)
            all_stemmed_docs_tokens.append(stemmed_tokens)
            
        with open(CACHE_FILE, "wb") as f:
            pickle.dump({
                "doc_ids": doc_ids,
                "all_stemmed_docs_tokens": all_stemmed_docs_tokens
            }, f)
        print("[INFO] Preprocessing selesai dan disimpan ke cache.")

    # 3. Training Word2Vec Skip-Gram (Manual dari Nol)
    vector_size = 20
    window_size = 2
    epochs = 40
    learning_rate = 0.05
    
    w2v = ManualWord2VecSkipGram(
        vector_size=vector_size,
        window_size=window_size,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=42
    )
    
    # Fit akan melatih model dan otomatis menulis pemetaan target-context ke x_train_y_train.txt
    w2v.fit(all_stemmed_docs_tokens, save_pairs_path="x_train_y_train.txt")
    
    print("[SUCCESS] Berhasil menghasilkan pemetaan x_train dan y_train di 'x_train_y_train.txt'.")
    print("[SUCCESS] Proses pelatihan Word2Vec manual telah diselesaikan.")
    print("Program selesai.")

if __name__ == "__main__":
    main()
