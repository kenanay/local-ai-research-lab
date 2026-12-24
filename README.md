# Local AI Research Lab
## Local-First, Uçtan Uca AI Systems Research & Learning Platform

**Sürüm:** 1.2  
**Mimari & Geliştirme:** Kenan AY — Kütahya-TÜRKİYE (2026)  
**Durum:** Active / Production-Ready Modular Lab

---

## 📋 Proje Özeti

Local AI Research Lab, yapay zeka sistemlerinin nasıl çalıştığını **veriden başlayarak uygulayarak öğreten** ve aynı zamanda gerçek verileri işleyerek **model tasarımı, eğitimi, değerlendirmesi, inference, serving ve gerçek AI uygulamaları geliştirilebilen** bir araştırma laboratuvarı platformudur.

### Temel Özellikler

- ✅ **Açıklama-Önce Yaklaşımı**: Her işlem matematiksel, algoritmik ve sistem seviyesinde açıklanır
- 🎓 **Öğrenme ve Profesyonel Mod**: Hem öğrenmek hem üretmek için
- 📊 **Modelden Bağımsız Veri Altyapısı**: Canonical dataset → çoklu model formatları
- 🔒 **Güvenlik ve PII Kontrolü**: Veri güvenliği ilk tasarımda
- 🔄 **Data Lineage ve Versioning**: İzlenebilir ve yeniden üretilebilir sistem
- 🚀 **Local-First, Execution-Target-Independent**: CPU'dan cluster'a ölçeklenebilir

---

## 🎯 Hedef AI Yaşam Döngüsü

```
Ham Veri
   ↓
Veri Alma / Ingestion
   ↓
Veri Formatları ve Depolama
   ↓
Normalize Etme / Temizleme / Kalite
   ↓
Canonical Dataset
   ↓
Tokenizer
   ↓
Tensor / Embedding
   ↓
Neural Network Temelleri
   ↓
Attention
   ↓
Transformer ve Diğer Mimariler
   ↓
Pretraining
   ↓
Post-Training (SFT, LoRA, DPO)
   ↓
Evaluation
   ↓
Inference
   ↓
Serving
   ↓
RAG / Tools / Agents / AI Applications
   ↓
Multimodal AI
   ↓
Distributed AI
   ↓
Production / MLOps / Monitoring
```

---

## 🏗️ Proje Yapısı

```
local-ai-research-lab/
│
├── frontend/                     # Next.js 14 + React + TypeScript + TailwindCSS UI
│   └── src/
│       ├── app/                  # layout.tsx, page.tsx, globals.css
│       ├── components/           # AppShell (Sidebar + ⌘K), JobsDrawer, MathFormula (KaTeX), ToastProvider
│       │   └── labs/             # 21 modüler laboratuvar sekmesi
│       ├── hooks/                # useLabState.ts
│       ├── lib/                  # api.ts (NEXT_PUBLIC_API_BASE_URL)
│       └── types/                # lab.ts
├── backend/                      # Modüler FastAPI backend (138+ endpoint)
│   ├── main.py                   # Uygulama girişi, lifespan, CORS
│   ├── core/                     # config.py, db.py (SQLite), jobs.py, security.py, state.py
│   └── routers/                  # 10 domain router (system, data, tokenizer, core_ml, training, rag, multimodal, systems, atlas_serving, production)
├── src/                          # Çekirdek AI sistem modülleri (27 paket)
├── tests/                        # Birim + FastAPI entegrasyon testleri (119 test)
├── scripts/                      # dev.sh (tek komutla başlatma)
├── Makefile                      # make dev / test / typecheck / check
└── .github/workflows/ci.yml      # Otomatik pytest + TypeScript CI
```

---

## 🚀 Başlangıç

### Gereksinimler

- Python 3.10+
- Node.js 18+
- (Opsiyonel) CUDA-capable GPU

### Kurulum

```bash
# Repository'yi klonla
git clone <repository-url>
cd local-ai-research-lab

# Python sanal ortamı oluştur
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Python bağımlılıklarını yükle
pip install -r requirements.txt

# Frontend bağımlılıklarını yükle
cd frontend
npm install
cd ..
```

### Geliştirme

```bash
# Tek komutla Backend (:8000) + Frontend (:3000) başlat
make dev

# Veya ayrı ayrı:
make backend   # http://127.0.0.1:8000 (Swagger: /docs)
make frontend  # http://localhost:3000

# Test ve tip kontrolü
make check     # pytest + frontend tsc --noEmit
```

---

## 📚 Temel Kavramlar

### Açıklama-Önce İlkesi

Her önemli işlem için şu sorular cevaplanır:
- **Ne yapıyoruz?**
- **Neden yapıyoruz?**
- **Matematiksel karşılığı nedir?**
- **Kodda nasıl karşılanıyor?**
- **Gerçek AI sistemlerinde neden kullanılıyor?**

### Öğrenme Modu vs Profesyonel Mod

| Öğrenme Modu | Profesyonel Mod |
|--------------|-----------------|
| İşlemleri adım adım gösterir | Performans odaklıdır |
| Matrisleri gösterir | Optimize GPU operasyonları |
| Attention elle hesaplanabilir | PyTorch SDPA kullanır |
| Basit training loop | Gelişmiş trainer |
| Her adımı açıklar | Otomatikleştirilmiştir |

### Progressive Disclosure

Karmaşıklık üç seviyede sunulur:
- **Seviye 1** — Özet (kullanıcı arayüzü)
- **Seviye 2** — Öğrenme / Açıklama (matematik ve algoritma)
- **Seviye 3** — Sistem / İleri Teknik Ayrıntı (donanım ve optimize kod)

---

## 🎓 Öğrenme Yolu

Platform üç ana çalışma yüzeyi sunar:

### 1. Guided Journey
Basitten zora sıralı öğrenme yolu. Veri → Tokenizer → Tensor → Neural Network → Attention → Transformer → Training → Inference → RAG → Distributed → Production

### 2. Lab & Simulator
Kavramları bağımsız olarak deneyleyebileceğin alanlar:
- Attention Simulator
- Tokenizer Lab
- GPU Memory Simulator
- RAG Simulator
- Distributed Training Simulator

### 3. Workspace
Gerçek projelerin yürütüldüğü alan. Dataset oluşturma, model eğitme, evaluation, deployment.

---

## 🔧 Geliştirme İlkeleri

### 1. Ham Verinin Korunması
`raw/` klasörü değiştirilmez. Türev veriler ayrı katmanlarda.

### 2. Modelden Bağımsız Veri
Canonical Dataset → Dataset Compiler → Çoklu format

### 3. Veri ile Eğitim Verisi Ayrımı
- Kurumsal/güncel bilgi → RAG
- Tablosal veri → SQL/DuckDB
- Model davranışı → SFT/LoRA
- Büyük metin → Pretraining
- Görsel+metin → VLM

### 4. Data Lineage
Her çıktının hangi kaynaktan üretildiği izlenebilir.

### 5. Immutable Datasets
Yayınlanmış dataset sürümleri değiştirilmez, yeni versiyon oluşturulur.

### 6. PII ve Güvenlik
Kişisel veri ve lisans kontrolü varsayılan davranış.

---

## 📖 Dokümantasyon

- [Proje İlkeleri](.kiro/steering/00-project-principles.md)
- [Matematik Açıklama Standardı](.kiro/steering/01-math-explanation-standard.md)
- [Öğrenme İçeriği Standardı](.kiro/steering/02-learning-content-standard.md)
- [Veri Yönetimi](.kiro/steering/03-data-management.md)
- [Kod Standartları](.kiro/steering/04-code-standards.md)
- [Detaylı Uygulama Planı](AI_Research_Lab_Uygulama_Plani_v1.2.md)

---

## 🛠️ Teknoloji Stack'i

### Backend
- **Python 3.10+**
- **FastAPI** - API framework
- **PyTorch** - Deep learning
- **Transformers** - Hugging Face
- **PyArrow / Parquet** - Veri formatı
- **DuckDB** - Analitik sorgular
- **SQLite/PostgreSQL** - Metadata

### Frontend
- **React 18+**
- **Next.js** - Framework
- **TypeScript** - Type safety
- **TailwindCSS** - Styling
- **KaTeX/MathJax** - Matematik gösterimi

### AI/ML
- **PyTorch** - Temel framework
- **Transformers** - Model library
- **Tokenizers** - Fast tokenization
- **Datasets** - Dataset library
- **PEFT** - LoRA/QLoRA
- **FAISS/Qdrant** - Vector database

---

## 🎯 MVP Özellikleri (Faz 1)

### Veri
- ✅ TXT, MD, PDF, CSV, XLSX import
- ✅ Parquet export
- ✅ SHA-256 hash
- ✅ Train/validation/test split

### Öğrenme
- ✅ Tokenizer Lab (Character, Word, BPE)
- ✅ Tensor Lab
- ✅ Embedding Lab
- ✅ Attention Lab
- ✅ Transformer Block

### Model
- ✅ Mini-GPT (10M-30M parametre)
- ✅ Training loop
- ✅ Checkpoint sistemi
- ✅ Live loss tracking

### Inference
- ✅ Text generation
- ✅ Basic sampling (temperature, top-k, top-p)

---

## 📊 İlerleme Durumu

- [x] Proje yapısı ve modüler mimari (`backend/routers/`, `frontend/src/components/labs/`)
- [x] Backend API (138+ endpoint, SQLite kalıcı JobManager, seçimli persistence, rapor export)
- [x] Frontend UI (kategorize sidebar, `⌘K` komut paleti, KaTeX formüller, Jobs çekmecesi, URL senkronizasyonu)
- [x] Veri ingestion, normalizasyon, kalite analizi ve canonical dataset pipeline
- [x] Tokenizer, Tensor/NN, Attention, Transformer, Mini-GPT, Training & Evaluation Lab
- [x] RAG, Fine-Tuning (LoRA/QLoRA/SFT), Multimodal (VLM), Distributed, Atlas, Post-Training, Inference/Serving, MLOps & AI Security Lab
- [x] Birim + FastAPI entegrasyon testleri ve GitHub Actions CI

---

## 🤝 Katkıda Bulunma

Bu proje açık bir araştırma ve öğrenme platformudur. Katkılarınızı bekliyoruz!

### Katkı Rehberi

1. `.kiro/steering/` altındaki ilkeleri okuyun
2. Issue açın veya mevcut issue'lardan birini seçin
3. Feature branch oluşturun
4. Kod standartlarına uygun geliştirme yapın
5. Test ekleyin
6. Pull request gönderin

### Kod Standartları

- Type hints kullanın
- Docstring ekleyin
- Tensor operasyonlarında shape bilgisi belirtin
- PII ve güvenlik kontrollerini unutmayın
- Data lineage için metadata ekleyin

---

## 📝 Lisans

[Lisans bilgisi eklenecek]

---

## 📧 İletişim & Geliştirici

- **Mimari & Geliştirme:** Kenan AY
- **Konum:** Kütahya-TÜRKİYE
- **Yıl:** 2026
- **GitHub:** https://github.com/kenanay/local-ai-research-lab

---

## 🙏 Teşekkürler

Bu proje şu kaynaklardan ilham almıştır:
- Attention Is All You Need (Vaswani et al., 2017)
- Hugging Face Transformers
- PyTorch Tutorials
- Fast.ai
- Andrej Karpathy's tutorials

---

## ⚡ Hızlı Başlangıç Komutları

```bash
# Proje kurulumu
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Backend başlat
python -m backend.main

# Frontend başlat (ayrı terminal)
cd frontend && npm run dev

# Test çalıştır
pytest tests/

# Lint kontrolü
pylint src/

# Type check
mypy src/
```

---

**Not:** Bu proje aktif geliştirme aşamasındadır. Özellikler ve API'lar değişebilir.
