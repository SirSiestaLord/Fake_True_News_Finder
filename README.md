# Yapay Zeka Destekli Sahte Haber Tespit Sistemi

Bu proje, doğal dil işleme (NLP) ve makine öğrenimi tekniklerini kullanarak metin verilerini analiz eden ve bir haberin "Gerçek" (Real) veya "Sahte" (Fake) olduğunu tahmin eden bir sistemdir. Kullanıcıların haber metinlerinin güvenilirliğini hızlı ve etkili bir şekilde analiz edebilmeleri için geliştirilmiştir.

## Proje Tanımı
Sistem, kullanıcı tarafından girilen veya yüklenen haber metinlerini dilsel kalıplar, kelime dağılımları ve bağlamsal ilişkiler üzerinden değerlendirir. Geliştirilen model, metin sınıflandırma tekniklerini kullanarak haberin doğruluğunu saptar ve sonuçları sade bir web arayüzünde sunar.

## Temel Özellikler (Fonksiyonel Gereksinimler)
* **Esnek Veri Girişi:** Kullanıcılar sisteme manuel olarak metin girebilir veya bir metin dosyası yükleyebilir.
* **Otomatik Ön İşleme:** Metinler üzerinde küçük harfe çevirme, noktalama işaretlerini temizleme ve durak kelimeleri (stopword) kaldırma gibi işlemler otomatik olarak uygulanır.
* **Gerçek Zamanlı Analiz:** Model, verilen metni analiz ederek "Fake News" veya "Real News" şeklinde anlık sınıflandırma yapar.
* **Kullanıcı Dostu Arayüz:** Tüm analiz süreçleri ve tahmin sonuçları modern bir web arayüzü üzerinden yönetilir.

## Teknik Detaylar
* **Vektörizasyon:** Metin verileri tokenize edilerek TF-IDF yöntemi ile sayısal vektörlere dönüştürülmüştür.
* **Model:** Sınıflandırma algoritması olarak Logistic Regression kullanılmıştır.
* **Performans Metrikleri:** Model başarısı; accuracy, precision, recall ve F1-score kriterleri ile değerlendirilmiştir.
* **Arayüz:** Web arayüzü geliştirme aşamasında Flask çatısı tercih edilmiştir.

## Kurulum ve Çalıştırma

1. **Depoyu Klonlayın:**

2. **Gerekli Paketleri Yükleyin:**

3. **Modeli Eğitin:**
   ```bash
   python model_train.py
   ```
   Model eğitimi iki adet cvs dosyasının yüklenmesi ile gerçekleşir. Biri Fake.cvs (sahte) , diğeri ise True.cvs (gerçek) haber olacak şekilde.

4. **Uygulamayı Başlatın:**
   ```bash
   python app.py
   ```
---
