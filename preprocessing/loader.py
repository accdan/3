import os
import json

class DatasetLoader:
    def __init__(self, folder_path="."):
        """
        Inisialisasi DatasetLoader dengan path folder tempat dataset berada.
        Secara default adalah root folder '.' (STKI/3).
        """
        self.folder_path = folder_path

    def load_json(self):
        """
        Fungsi untuk meload manhwa_data.json.
        Mengembalikan dictionary dengan key ID manhwa dan value dictionary lengkap.
        """
        documents = {}
        # Coba langsung cari di folder_path
        filepath = os.path.join(self.folder_path, "manhwa_data.json")
        
        # Jika tidak ada, coba cari satu tingkat ke atas atau di folder saat ini
        if not os.path.exists(filepath):
            filepath = "manhwa_data.json"
            
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as file:
                data = json.load(file)
                for item in data:
                    documents[item["id"]] = item
        else:
            print(f"[ERROR] File manhwa_data.json tidak ditemukan di: {os.path.abspath(filepath)}")
        return documents

    def load_documents(self):
        """
        Fungsi general untuk meload dokumen.
        """
        return self.load_json()
