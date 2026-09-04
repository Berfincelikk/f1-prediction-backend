# F1 Prediction System

Formula 1 yarışları için qualifying ve race pozisyon tahmini yapan makine öğrenmesi tabanlı sistem.

## Sistem Akışı

Jolpica F1 API
→ SQL Server
→ Python / Feature Engineering
→ Random Forest Modelleri
→ FastAPI
→ Streamlit

## Özellikler

- 2018+ Formula 1 tarihsel verileri
- SQL Server veritabanı
- Qualifying tahmini
- Race pozisyon tahmini
- Qualifying sonucunu race tahminine aktarma
- Pole, podyum, Top 5, Top 10 ve kazanma olasılıkları
- Walk-forward model değerlendirmesi
- Gelecek yarışlar için otomatik tahmin
- FastAPI backend
- Streamlit kullanıcı arayüzü

## Kullanılan Teknolojiler

- Python
- Pandas
- Scikit-learn
- SQL Server
- FastAPI
- Streamlit
- Jolpica F1 API

## Model

Tahmin modellerinde Random Forest kullanılmıştır.

Qualifying ve race için ayrı modeller geliştirilmiştir. Model çıktılarındaki olasılıklar, Random Forest tahmin dağılımından elde edilen model tabanlı olasılık tahminleridir.
