# LLT adaylarını ekip arasında dağıtma

Herkeste aynı proje kopyası, bu klasör ve ana fazların Python bağımlılıkları bulunmalı. Aynı Python ve kütüphane sürümlerini kullanın. Ortak LLT, OpenVSP, itki tabloları ve sabitler projeden okunur. ZIP yalnızca atanmış adayları ve kontrol bilgilerini taşır. Kod ve ortak dosyalar SHA-256 ile karşılaştırılır. Python ortamı karşılaştırılmaz.

Komutları bölmeişi klasöründe çalıştırın.

Üyede beş faz tamamlandıktan sonra doğrulama veya ZIP oluşturma kesilirse `ara_sonucN` klasörünü koruyup `python çalıştır.py` komutunu tekrarlayın. Program aynı parçanın hesaplarını yeniden doğrular ve paketler. Yeni bir dağıtıma geçerken varsa eski ara klasörü de arşivleyin.

Birleştirmede faz satırı mevcut olup uygunluk durumu `veri_eksik` olan aday genel listede kalır. Eksik satır, kimlik uyuşmazlığı ve açık veri hatası hâlâ reddedilir.

1. Sorumlu `python bol.py 4` çalıştırır. Varsayılan kaynak Scripts/kanat_kuyruk_govde_kutleli.csv. Başka pervaneli aday tablosu için `--kutle dosya.csv` ekleyin. dagitim/plan.json sizde kalsın. Her üyeye dagitim/veriN.zip gönderin.
2. Üye ZIP içindeki veriN klasörünü doğrudan bölmeişi içine koyar. Tek veri klasörü bulunmalı. `python çalıştır.py` çalıştırıp otomatik üretilen sonucN.zip dosyasını gönderir.
3. Sorumlu ZIP içindeki klasörleri tümsonuçlar altına koyar. Örneğin tümsonuçlar/sonuc1/parca.json. `python sonuc_merger.py` çalıştırır. Teslim listesi nihai/tum_adaylar_siralama.csv. VLM için ön seçim nihai/vlm_ilk_500_aday.csv. VLM çözümü yapılmaz.

Beş faz ve sıralama ana kodun varsayılan ayarlarını kullanır. Parçaların seyir puanları geçicidir. Nihai puanlar tüm adaylar üzerinden hesaplanır. Uygunsuz veya koşullu adaylar genel listede kalır. Hata halinde belirtilen parçayı kontrol edin. Yeniden çalıştırmadan önce eski çıktıları başka yere taşıyın. Yeni dağıtım için dagitim, tümsonuçlar ve nihai klasörlerini birlikte arşivleyin.

Testi `python test_sentetik.py` ile tekrarlayabilirsiniz. Geçici veriler bu klasörde oluşturulur ve temizlenir.

Kalkış tasarım puanı da gruba bağlıdır. Ana kalkış modülü bu formülü ayrı bir fonksiyon olarak sunmadığı için ortak.py içindeki kalkis_puanlarini_yenile aynı formülü varsayılan 20 m hedefiyle uygular. Ana formül veya varsayılanlar değişirse bu fonksiyonu kontrol edin ve testi tekrarlayın. VLM ön seçiminde varsayılan olarak koşullu ve uygunsuz adaylar da bulunabilir. Teslimde gorev_uygunluk_durumu sütununu dikkate alın.

Özel aday tablolarındaki kimliklerin ortak referans tablolarında karşılığı bulunmalı. Test, proje tablolarının geçici kopyasında kütleleri ve ilgili kimlikleri değiştirir. Testin amacı dağıtımın sonuçları koruduğunu sınamaktır.
