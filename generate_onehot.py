import os
import pickle
import numpy as np

# ─────────────────────────────────────────────
# 1. Muat corpus dari cache
# ─────────────────────────────────────────────
CACHE_FILE = "corpus_cache.pkl"
OUTPUT_FILE = "one_hot_encoding.txt"
WINDOW_SIZE = 2

if not os.path.exists(CACHE_FILE):
    print(f"[ERROR] File '{CACHE_FILE}' tidak ditemukan. Jalankan main.py terlebih dahulu.")
    exit(1)

print("[INFO] Memuat corpus dari cache...")
with open(CACHE_FILE, "rb") as f:
    cache_data = pickle.load(f)

if "all_stemmed_docs_tokens" in cache_data:
    all_stemmed_docs_tokens = cache_data["all_stemmed_docs_tokens"]
elif "all_stemmed_docs_str" in cache_data:
    all_stemmed_docs_tokens = [s.split() for s in cache_data["all_stemmed_docs_str"]]
else:
    print("[ERROR] Format cache tidak dikenali.")
    exit(1)

# ─────────────────────────────────────────────
# 2. Bangun Vocabulary
# ─────────────────────────────────────────────
print("[INFO] Membangun vocabulary...")
unique_words = set()
for tokens in all_stemmed_docs_tokens:
    for token in tokens:
        unique_words.add(token)

vocab = sorted(list(unique_words))
vocab_size = len(vocab)
word_to_idx = {word: i for i, word in enumerate(vocab)}
idx_to_word = {i: word for i, word in enumerate(vocab)}

print(f"[INFO] Ukuran Vocabulary : {vocab_size} kata")

# ─────────────────────────────────────────────
# 3. Generate Training Pairs (Skip-Gram)
# ─────────────────────────────────────────────
print("[INFO] Membuat pasangan Skip-Gram...")
pairs = []
for tokens in all_stemmed_docs_tokens:
    for i, target_word in enumerate(tokens):
        if target_word not in word_to_idx:
            continue
        target_idx = word_to_idx[target_word]
        start = max(0, i - WINDOW_SIZE)
        end = min(len(tokens), i + WINDOW_SIZE + 1)
        for j in range(start, end):
            if i != j:
                context_word = tokens[j]
                if context_word in word_to_idx:
                    context_idx = word_to_idx[context_word]
                    pairs.append((target_idx, context_idx))

print(f"[INFO] Total pasangan    : {len(pairs)}")

# ─────────────────────────────────────────────
# 4. Fungsi One-Hot Encoding
# ─────────────────────────────────────────────
def one_hot(idx, size):
    vec = np.zeros(size, dtype=int)
    vec[idx] = 1
    return vec

def vec_to_str(vec):
    """Ubah vektor numpy ke string angka dipisah spasi."""
    return " ".join(map(str, vec.tolist()))

# ─────────────────────────────────────────────
# 5. Tulis ke File .txt
# ─────────────────────────────────────────────
print(f"[INFO] Menulis one-hot encoding ke '{OUTPUT_FILE}'...")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    # ── Header ──
    f.write("ONE-HOT ENCODING: x_train DAN y_train (WORD2VEC SKIP-GRAM MANUAL)\n")
    f.write("=" * 70 + "\n")
    f.write(f"Total Pasangan (Training Pairs) : {len(pairs)}\n")
    f.write(f"Ukuran Kosa Kata (Vocab Size)   : {vocab_size}\n")
    f.write(f"Window Size                     : {WINDOW_SIZE}\n")
    f.write(f"Dimensi One-Hot Vector          : {vocab_size} (satu '1' per vektor)\n")
    f.write("\n")

    # ── Kamus Indeks Kata ──
    f.write("KAMUS INDEKS KATA (word -> index)\n")
    f.write("-" * 40 + "\n")
    for word, idx in word_to_idx.items():
        f.write(f"  [{idx:>4}] {word}\n")
    f.write("\n")

    # ── One-Hot Encoding per Pasangan ──
    f.write("PASANGAN ONE-HOT ENCODING\n")
    f.write("=" * 70 + "\n")
    f.write("Format setiap baris:\n")
    f.write("  No | x_idx (target) | y_idx (context) | x_word | y_word\n")
    f.write("  x_train: <vektor one-hot, panjang = vocab_size>\n")
    f.write("  y_train: <vektor one-hot, panjang = vocab_size>\n")
    f.write("=" * 70 + "\n\n")

    for pair_num, (target_idx, context_idx) in enumerate(pairs, start=1):
        target_word  = idx_to_word[target_idx]
        context_word = idx_to_word[context_idx]

        x_vec = one_hot(target_idx,  vocab_size)
        y_vec = one_hot(context_idx, vocab_size)

        f.write(f"Pair {pair_num}\n")
        f.write(f"  x_train : idx={target_idx:<4} word='{target_word}'\n")
        f.write(f"  x_onehot: [{vec_to_str(x_vec)}]\n")
        f.write(f"  y_train : idx={context_idx:<4} word='{context_word}'\n")
        f.write(f"  y_onehot: [{vec_to_str(y_vec)}]\n")
        f.write("\n")

        # Progress setiap 1000 pasangan
        if pair_num % 1000 == 0:
            print(f"  ... sudah ditulis {pair_num}/{len(pairs)} pasangan")

print(f"[SUCCESS] File '{OUTPUT_FILE}' berhasil dibuat!")
print(f"          Total baris one-hot : {len(pairs)} pasangan x 2 vektor")
print(f"          Dimensi setiap vektor: {vocab_size}")
