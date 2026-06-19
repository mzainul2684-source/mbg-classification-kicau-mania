# MBG Tweet Classification

MBG Tweet Classification adalah project klasifikasi teks multi-kelas untuk mengelompokkan tweet bahasa Indonesia terkait program Makan Bergizi Gratis (MBG) ke dalam beberapa kategori topik.

Project ini dibuat dalam konteks lomba klasifikasi tweet, dengan metrik utama **Balanced Accuracy**. Model yang digunakan adalah **IndoBERT** karena model ini lebih sesuai untuk pemrosesan teks berbahasa Indonesia.

## Problem Statement

Program Makan Bergizi Gratis (MBG) menjadi salah satu topik yang banyak dibahas di media sosial. Tweet terkait MBG dapat berisi berbagai sudut pandang, seperti anggaran, kualitas pangan, distribusi, ekonomi, tata kelola, sasaran penerima, politik, dan topik lainnya.

Tujuan project ini adalah membangun model klasifikasi multi-kelas yang dapat memprediksi kategori topik dari tweet terkait MBG secara otomatis.

## Competition Context

Dataset yang digunakan berasal dari panitia lomba dan terdiri dari:

| File                          | Description                                             |
| ----------------------------- | ------------------------------------------------------- |
| `case_1_labeled_data.xlsx`    | Data latih berisi 5.000 tweet yang sudah memiliki label |
| `case_1_text_to_predict.xlsx` | Data uji berisi 1.500 tweet tanpa label                 |
| `case_1_template_sheet.xlsx`  | Template submission berisi ID data uji                  |

Metrik evaluasi lomba:

```txt
Balanced Accuracy
```

Aturan utama:

* Hanya menggunakan data yang diberikan oleh panitia
* Tidak menambahkan data eksternal
* Tidak melakukan human labeling tambahan
* Pretrained model diperbolehkan
* Source code wajib dikumpulkan
* Submission harus mengikuti format template

## Labels

Model mengklasifikasikan tweet ke dalam 8 kategori:

| Label            |
| ---------------- |
| Anggaran         |
| Kualitas Pangan  |
| Distribusi       |
| Ekonomi          |
| Tata Kelola      |
| Sasaran Penerima |
| Politik          |
| Lainnya          |

## Dataset

Data latih memiliki kolom utama:

| Column      | Description                   |
| ----------- | ----------------------------- |
| `full_text` | Isi tweet terkait program MBG |
| `label`     | Kategori topik tweet          |

Data uji memiliki kolom utama:

| Column      | Description                    |
| ----------- | ------------------------------ |
| `full_text` | Isi tweet yang akan diprediksi |

Ukuran dataset:

| Data       |  Size |
| ---------- | ----: |
| Train data | 5.000 |
| Test data  | 1.500 |

## Approach

Strategi awal yang dipertimbangkan adalah menggunakan ensemble beberapa model seperti IndoBERT, XLM-R, atau RoBERTa. Namun, pendekatan tersebut membutuhkan waktu training lebih lama dan implementasi yang lebih kompleks.

Pendekatan final yang digunakan adalah satu model IndoBERT dengan hyperparameter tuning dan cross-validation. Strategi ini dipilih karena lebih sederhana, lebih cepat, tetap kompetitif, dan mudah dijelaskan secara metodologis.

## Model

Model yang digunakan:

```txt
indobenchmark/indobert-base-p2
```

IndoBERT dipilih karena telah dilatih pada korpus Bahasa Indonesia, sehingga lebih sesuai untuk memahami konteks tweet berbahasa Indonesia dibandingkan model BERT umum.

## Preprocessing

Tahapan preprocessing yang digunakan:

* Mengubah teks menjadi lowercase
* Menghapus URL
* Menghapus mention
* Menghapus newline
* Merapikan whitespace berlebih

Preprocessing dibuat tetap ringan karena model berbasis Transformer cenderung lebih baik jika teks tidak terlalu banyak kehilangan konteks asli. Oleh karena itu, punctuation dan hashtag tidak dihapus secara agresif.

## Workflow

Alur kerja project:

1. Load data train, data test, dan template submission
2. Membersihkan teks tweet
3. Melakukan label encoding
4. Melakukan tokenization menggunakan IndoBERT tokenizer
5. Melakukan hyperparameter tuning dengan cross-validation
6. Memilih konfigurasi terbaik berdasarkan Balanced Accuracy
7. Melatih ulang model final menggunakan seluruh data train
8. Melakukan prediksi pada 1.500 data test
9. Menyimpan hasil prediksi ke file submission Excel

## Hyperparameter Tuning

Tuning dilakukan menggunakan stratified 5-fold cross-validation pada data train berlabel.

Konfigurasi awal yang dipertimbangkan:

```txt
learning_rates = [1e-5, 2e-5, 3e-5]
epochs_list = [2, 3, 4]
n_folds = 5
```

Karena kombinasi tersebut terlalu berat untuk dijalankan di CPU, konfigurasi tuning disederhanakan menjadi:

```txt
learning_rates = [2e-5, 3e-5]
epochs_list = [2, 3]
n_folds = 5
```

Hasil tuning terbaik:

| Metric                    |  Score |
| ------------------------- | -----: |
| Average Balanced Accuracy | 0.6530 |

Konfigurasi terbaik:

| Parameter     | Value  |
| ------------- | ------ |
| Learning rate | `2e-5` |
| Epoch         | `2`    |

## Final Training Configuration

Setelah konfigurasi terbaik diperoleh, model final dilatih ulang menggunakan seluruh 5.000 data train berlabel.

| Parameter     | Value                            |
| ------------- | -------------------------------- |
| Model         | `indobenchmark/indobert-base-p2` |
| Learning rate | `2e-5`                           |
| Epoch         | `2`                              |
| Batch size    | `16`                             |
| Max length    | `128`                            |
| Device        | Google Colab GPU Tesla T4        |

Training final dilakukan menggunakan GPU Google Colab untuk mempercepat proses fine-tuning.

## Evaluation

Evaluasi utama dilakukan menggunakan stratified 5-fold cross-validation pada data train berlabel. Metrik yang digunakan adalah **Balanced Accuracy**, sesuai dengan metrik resmi lomba.

Hasil terbaik dari proses tuning:

| Metric                    |  Score |
| ------------------------- | -----: |
| Average Balanced Accuracy | 0.6530 |

Setelah tuning selesai, model final dilatih ulang menggunakan seluruh data train untuk menghasilkan prediksi pada data test.

Catatan: Data test tidak memiliki label, sehingga metrik seperti precision, recall, dan F1-score tidak dihitung pada prediksi final. Evaluasi tambahan dengan validation split dapat ditambahkan pada pengembangan berikutnya.

## Prediction Distribution

Distribusi hasil prediksi pada 1.500 data test:

| Label            | Count |
| ---------------- | ----: |
| Kualitas Pangan  |   364 |
| Anggaran         |   246 |
| Politik          |   210 |
| Lainnya          |   191 |
| Distribusi       |   150 |
| Tata Kelola      |   146 |
| Sasaran Penerima |   138 |
| Ekonomi          |    55 |

Distribusi prediksi tidak menunjukkan indikasi model collapse karena hasil prediksi tersebar ke seluruh kategori.

## Submission Format

Template submission berisi ID data uji:

```txt
TXT1
TXT2
...
TXT1500
```

Output final menambahkan kolom `label` sesuai hasil prediksi model.

Contoh format submission:

| id   | label           |
| ---- | --------------- |
| TXT1 | Politik         |
| TXT2 | Anggaran        |
| TXT3 | Kualitas Pangan |

File submission akhir disimpan dalam format Excel.

## Result & Output

Output utama dari project ini adalah file submission:

```txt
kicau_mania.xlsx
```

File tersebut berisi hasil prediksi untuk 1.500 tweet test sesuai format template submission.

## Project Structure

```txt
mbg-classification-kicau-mania/
├── data/
├── notebook/
├── output/
├── src/
├── .gitignore
├── README.md
└── requirements.txt
```

Deskripsi folder:

| Folder / File      | Description                                         |
| ------------------ | --------------------------------------------------- |
| `data/`            | Berisi dataset train, test, dan template submission |
| `notebook/`        | Berisi notebook eksperimen dan training             |
| `output/`          | Berisi file hasil prediksi                          |
| `src/`             | Berisi script utama untuk training dan prediction   |
| `requirements.txt` | Daftar dependency project                           |
| `README.md`        | Dokumentasi project                                 |

## Setup Environment

Clone repository:

```bash
git clone https://github.com/mzainul2684-source/mbg-classification-kicau-mania.git
```

Masuk ke folder project:

```bash
cd mbg-classification-kicau-mania
```

Buat virtual environment:

```bash
python -m venv venv
```

Aktivasi virtual environment.

Untuk Command Prompt:

```bash
venv\Scripts\activate
```

Untuk Windows PowerShell:

```bash
venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Jalankan script utama:

```bash
python src/kicau_mania_case1.py
```

Pastikan file dataset sudah tersedia di folder `data/` sebelum menjalankan script.

## Requirements

Dependency utama yang digunakan:

* Python
* Pandas
* NumPy
* Scikit-learn
* SciPy
* PyTorch
* Transformers
* Datasets
* Accelerate
* PEFT
* OpenPyXL

Versi package yang digunakan pada Google Colab:

```txt
transformers==4.41.2
peft==0.11.1
accelerate==0.30.1
```

Contoh isi `requirements.txt`:

```txt
transformers==4.41.2
datasets
torch
accelerate==0.30.1
peft==0.11.1
pandas
scikit-learn
openpyxl
scipy
```

## Notes

Project ini dibuat sebagai project klasifikasi teks berbasis Natural Language Processing untuk tweet berbahasa Indonesia. Fokus utama project adalah membangun pipeline yang valid, kompetitif, reproducible, dan sesuai aturan lomba.

Pengembangan lanjutan yang dapat dilakukan:

* Menambahkan validation split khusus untuk laporan portofolio
* Menambahkan precision, recall, macro F1-score, dan weighted F1-score
* Menambahkan confusion matrix
* Menambahkan classification report
* Melakukan analisis error pada hasil prediksi
* Melakukan eksperimen multi-seed
* Membandingkan performa dengan model lain seperti XLM-R atau IndoBERT Large
* Membuat demo sederhana menggunakan Streamlit atau Gradio
