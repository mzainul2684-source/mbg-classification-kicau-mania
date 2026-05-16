# MBG Tweet Classification

Klasifikasi multi-kelas tweet program Makan Bergizi Gratis menggunakan IndoBERT.

## Model
- indobenchmark/indobert-base-p2

## Label
- Anggaran
- Kualitas Pangan
- Distribusi
- Ekonomi
- Tata Kelola
- Sasaran Penerima
- Politik
- Lainnya

## Preprocessing
- lowercase
- remove URL
- remove mention
- normalize whitespace

## Hyperparameter
- learning rate: 2e-5
- epoch: 2
- batch size: 16

Hyperparameter tuning awal dilakukan menggunakan stratified 5-fold cross-validation pada local environment (CPU). Training final dilakukan menggunakan GPU Google Colab untuk efisiensi komputasi.

## Struktur Folder

```text
mbg-classification/
├── data/
├── notebook/
├── output/
├── src/
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup Environment

Buat virtual environment:

```bash
python -m venv venv
```

Aktivasi virtual environment:

Command Prompt (CMD):

```cmd
venv\Scripts\activate
```

Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

Install dependency:

```bash
pip install -r requirements.txt
```

## Cara Menjalankan

Jalankan training dan prediction:

```bash
python src/kicau_mania_case1.py
```

## Output

File submission Excel akan disimpan di folder `output/`.