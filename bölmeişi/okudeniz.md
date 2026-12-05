# Deniz ve ekip için aday bölme ve birleştirme rehberi

Bu rehberde **Deniz** işi dağıtan ve sonuçları birleştiren kişi, **üye** ise kendisine gelen parçayı çalıştıran kişi. Örnek dört parçalı. `N` gördüğün yerde parça numaranı düşün. Örneğin ikinci parçanın girdisi `veri2`, çıktısı `sonuc2` olur.

| Rol | Elinde ne olmalı? | Komut | Kime ne gönderilecek? |
|---|---|---|---|
| Deniz, dağıtım | Pervaneli aday tablosu ve ortak proje | `python bol.py 4` | Her üyeye kendi `veriN.zip` dosyası |
| Üye, hesaplama | Ortak proje ve ZIP’ten çıkarılmış tek bir `veriN/` klasörü | `python çalıştır.py` | Deniz’e `sonucN.zip` |
| Deniz, birleştirme | İlk dağıtımın `plan.json` dosyası ve açılmış bütün sonuç klasörleri | `python sonuc_merger.py` | Kontrolden sonra `nihai/tum_adaylar_siralama.csv` |

**Üyeysen 1. ve 3. bölümleri uygula.** Deniz kendi bilgisayarında da bir parça hesaplayacaksa aynı üye adımlarını izler.

## 1. Herkesin yapacağı hazırlık

### Projeyi aynı sürüme getirin

Dağıtımdan önce herkes aynı proje kopyasını alsın. Git kullanıyorsanız aynı commit’te olun ve yerel değişiklikleri kontrol edin. Henüz Git’e eklenmemiş dosyalar varsa bunları da ekibe ulaştırın. **Tek başına veri ZIP’i yeterli değildir.** Büyük ortak tablolar ZIP’e konmaz.

Projedeki yerleşim aşağıdaki gibi olmalı. Ağaçta yalnızca ilgili dosyalar gösteriliyor. `Scripts` içindeki diğer Python dosyalarını da koruyun.

```text
ATA_Sizing_Optimization/
├── openvsp_llt_flapli_aday_ozet.csv
├── openvsp_llt_flapsiz_aday_ozet.csv
├── openvsp_llt_flapsiz_polar_detay.csv
├── Scripts/
│   ├── aday_siralama.py
│   ├── kanat_kuyruk_govde_kutleli.csv
│   ├── itki_tablosu.csv
│   ├── sabitler.txt
│   ├── llt_flapli_coklu_re.csv
│   └── llt_flapsiz_coklu_re.csv
└── bölmeişi/
    ├── bol.py
    ├── çalıştır.py
    ├── sonuc_merger.py
    ├── ortak.py
    ├── test_sentetik.py
    └── okudeniz.md
```

`bölmeişi` ve `Scripts` yan yana kalmalı. `ortak.py` diğer komutların kullandığı yardımcı modüldür. Ayrıca çalıştırılmaz. Dağıtım başladıktan sonra bu iki klasörün doğrudan içindeki Python dosyalarını, ortak tabloları ve sabitleri değiştirmeyin. Yeni bir Python dosyası eklemek bile sürüm kontrolünü etkiler.

### Terminali açın

Projenin ana klasöründe terminal açtıysanız şu komutu yazın. Terminal zaten `bölmeişi` içindeyse bu adımı atlayın.

```sh
cd "bölmeişi"
```

Bundan sonraki bütün komutları burada çalıştırın. Windows’ta Dosya Gezgini ile `bölmeişi` klasörüne girip adres çubuğuna `powershell` yazıp Enter’a da basabilirsiniz. Terminalden çalıştırırsanız hata mesajı ekranda kalır.

Projenin Python ortamını etkinleştirin ve sürümleri kontrol edin.

```sh
python --version
python -c "import numpy, pandas; print(numpy.__version__, pandas.__version__)"
```

Bilgisayarınızda komut `python3` veya `py` ise rehberdeki `python` yerine onu kullanın. Paket eksikse Deniz’in kullandığı sürümleri aynı Python ortamına kurun. **Sistem Python ve paket sürümlerini otomatik karşılaştırmaz.** Kod ve ortak dosya içeriklerini SHA-256 ile karşılaştırır.

## 2. Deniz adayları nasıl dağıtacak?

1. Önceki bir çalışma varsa 6. bölümdeki arşivleme adımını tamamla.
2. Kaç parça istediğini belirle. Sayı en az 1, en fazla aday sayısı olabilir. Dört bilgisayara birer parça vermek için aşağıdaki komutu çalıştır.

```sh
python bol.py 4
```

Buradaki `4`, **üretilecek ZIP sayısıdır**. Her ZIP’e dört aday koymak anlamına gelmez. Adaylar kaynak sırasıyla, sayıları en fazla bir farklı olacak şekilde bölünür. Her adayın beş fazı aynı üyede hesaplanır. Parçalar aday sayısına göre dengelenir, çalışma süresine göre değil.

Varsayılan girdi `../Scripts/kanat_kuyruk_govde_kutleli.csv`. Başka tablo kullanacaksan yukarıdaki komutun **yerine** şu biçimi kullan. Örnekteki yolu kendi dosyanın yoluyla değiştir.

```sh
python bol.py 4 --kutle "../Scripts/ozel_adaylar.csv"
```

Tablo pervane bilgisi içermeli. Kod bölmeden önce aday kimliklerini oluşturur veya mevcut kimlikleri doğrular. Aynı `konfigurasyon_id` iki kez bulunamaz. Özel adayların ortak LLT ve OpenVSP tablolarında karşılığı olmalı. `--kutle` ortak tabloları yeniden üretmez.

3. Terminaldeki toplam aday sayısını not et. Aşağıdaki yapının oluştuğunu kontrol et.

```text
bölmeişi/
├── dagitim/
│   ├── plan.json
│   ├── veri1.zip
│   ├── veri2.zip
│   ├── veri3.zip
│   └── veri4.zip
└── tümsonuçlar/
```

4. Her üyeye farklı bir ZIP gönder ve kime hangi numarayı verdiğini not et. **`dagitim/plan.json` sende, aynı yerde kalsın.** Dosya koşu kimliğini, parça başına beklenen adayları ve kontrol bilgilerini içerir. Üyeye göndermen gerekmez.

Bir üye ZIP’i kaybederse `dagitim/` içindeki aynı ZIP’i tekrar gönder. Yeniden bölmek yeni bir koşu kimliği üretir. Eski ve yeni koşunun sonuçları birlikte kullanılamaz.

## 3. Üye gelen ZIP’i nasıl çalıştıracak?

Örnekte sana `veri2.zip` geldi.

1. ZIP’i aç. İçindeki **`veri2` klasörünü olduğu gibi** `çalıştır.py` dosyasının yanına sürükle. Klasörün adını değiştirme. Dosyalarını tek tek dışarı çıkarma.
2. Şu yerleşimi kontrol et.

```text
bölmeişi/
├── çalıştır.py
├── ortak.py
└── veri2/
    ├── kanat_kuyruk_govde_kutleli.csv
    └── parca.json
```

**Doğru yol** `bölmeişi/veri2/parca.json`. ZIP programı `veri2/veri2/` oluşturduysa içteki klasörü bir üst seviyeye çıkar. Yalnız ZIP’i bırakmak yeterli olmaz. Aynı anda yalnız bir `veriN/` klasörü bulunmalı.

3. Terminalde aşağıdaki komutu çalıştır. Parça numarası yazmana, kodu açmana veya dosya yolu değiştirmen gerekmez.

```sh
python çalıştır.py
```

4. Program kalkış, tırmanış, yük bırakma, iniş ve seyir hesaplarını yapar. Terminali açık tut. Bir fazın çıktısını görmek bütün işlemin bittiği anlamına gelmez. **`Gönderilecek dosya` mesajını bekle.**
5. `bölmeişi/sonuc2/` ve `bölmeişi/sonuc2.zip` oluşur. **Deniz’e yalnızca `sonuc2.zip` gönder.** Tekrar ZIP yapma. CSV’leri Excel’de açıp kaydetme. Kontroller dosyaların içeriğine bağlıdır.

Birden fazla parça aldıysan ilk parça bitince `veri2/` klasörünü başka yere taşı. Sonraki `veriN/` klasörünü koyup aynı komutu tekrarla. Her parçanın ZIP’ini ayrı gönder. İşlem yarıda kesildiyse tamamlanmış ZIP varsayma. Hata mesajını ve parça numarasını Deniz’e ilet.

## 4. Deniz sonuçları nasıl birleştirecek?

1. Gelen ZIP’leri `tümsonuçlar/` dışında sakla. Her ZIP’i açıp içindeki `sonucN/` klasörünü `tümsonuçlar/` içine sürükle. Geliş sırası önemli değil.
2. Dört parça dağıttıysan aşağıdaki dört klasörün de bulunması gerekir.

```text
bölmeişi/
├── sonuc_merger.py
├── dagitim/
│   └── plan.json
└── tümsonuçlar/
    ├── sonuc1/
    │   ├── parca.json
    │   ├── faz_kosusu.json
    │   ├── kanat_kuyruk_govde_kutleli.csv
    │   ├── kalkis_sonuclari.csv
    │   ├── tirmanis_sonuclari.csv
    │   ├── seyir_optimizasyon_sonuclari.csv
    │   ├── yuk_birakma_sonuclari.csv
    │   └── inis_sonuclari.csv
    ├── sonuc2/
    ├── sonuc3/
    └── sonuc4/
```

Her sonuç klasörünün içinde aynı dosyalar bulunur. **Doğru yol** `tümsonuçlar/sonuc1/parca.json`. Faz CSV’lerini tek klasörde toplama. Dosya adları aynı olduğu için birbirlerinin üzerine yazılabilir. ZIP’leri, kopya klasörleri ve notlarını `tümsonuçlar/` içine koyma.

3. Terminalde çalıştır.

```sh
python sonuc_merger.py
```

4. Birleştirici dağıtım planını, dosya içeriklerini ve her fazın aday kimliklerini kontrol eder. Satırları `konfigurasyon_id` ile eşleştirir. Tüm adayları birlikte değerlendirip ana sıralama kodunu bir kez çalıştırır. Başarılı olursa terminalde aday sayısı ve `nihai/` yolu görünür.

**Kendi parçanı da hesapladıysan** oluşan `bölmeişi/sonucN/` klasörünü doğrudan `tümsonuçlar/` içine kopyalayabilirsin. Aynı parçayı ZIP’ten ikinci kez ekleme.

## 5. Hangi dosyayı teslim edeceksin?

| Dosya | Ne için kullanılır? |
|---|---|
| `nihai/tum_adaylar_siralama.csv` | Bütün adayların nihai sırası, uygunluğu, enerjisi ve puanları. Genel teslim listesi budur. |
| `nihai/vlm_ilk_500_aday.csv` | Ana kodun varsayılanlarına göre en fazla 500 adaylık VLM ön seçimi. VLM çözümü yapılmaz. |
| `nihai/plan.json`, `nihai/faz_kosusu.json`, kütle ve faz CSV’leri | Sonucun hangi dağıtımdan ve girdilerden üretildiğini incelemek için saklanır. |

### Teslim öncesi kontrol

- Genel listedeki veri satırı sayısı dağıtımda not ettiğin aday sayısıyla eşleşmeli. Başlık satırını sayma.
- `sira` sıralamayı, `konfigurasyon_id` adayın kimliğini gösterir. Farklı parçalardaki yerel satır numaralarını kimlik olarak kullanma.
- **İlk sırada olmak, bütün fazları geçmek anlamına gelmez.** `gorev_uygunluk_durumu` sütununa bak. `uygun` tüm koşulları geçen, `kosullu` varsayıma veya koşula bağlı, `uygunsuz` bir kısıtı ihlal eden adaydır. VLM ön seçiminde de koşullu ve uygunsuz adaylar bulunabilir.
- Yalnız tam uygun adaylar isteniyorsa genel listenin bir kopyasında `gorev_uygunluk_durumu = uygun` filtresi uygula. Hiç satır kalmazsa **tam uygun aday yok** diye bildir.
- Enerji bütçesi için `gercek_toplam_enerji_Wh`, enerji puanı için `puan_enerji_60`, genel puan için `toplam_performans_puani` sütunlarını kullan.

Parça içindeki seyir puanları geçicidir. Birleştirilmiş seyir CSV’sinden bu geçici puanlar çıkarılır. Nihai enerji puanı yaklaşma bütçesini de içeren görev enerjisinden hesaplanır. Kalkış tasarım puanı da tüm grup için yeniden hesaplanır. **Teslim için parçaların CSV’lerini elle alt alta ekleme.**

## 6. Aynı parçayı tekrarlamak ve yeni koşu başlatmak

| Yapmak istediğin işlem | İzlenecek yol |
|---|---|
| Üye aynı parçayı tekrar hesaplayacak | Varsa eski `sonucN/` ve `sonucN.zip` dosyalarını başka yere taşı. Aynı dağıtımın `veriN/` klasörüyle `python çalıştır.py` çalıştır. |
| Deniz hatalı parçayı değiştirecek | Eski `tümsonuçlar/sonucN/` klasörünü dışarı taşı. Yeni ZIP’teki klasörü onun yerine koy. Diğer geçerli parçaları ve `dagitim/plan.json` dosyasını koru. |
| Deniz aynı koşuyu tekrar birleştirecek | Varsa eski `nihai/` klasörünü arşive taşı. `python sonuc_merger.py` komutunu tekrar çalıştır. |
| Deniz yeni adaylarla, yeni kodla veya farklı parça sayısıyla başlayacak | Eski `dagitim/`, `tümsonuçlar/` ve `nihai/` klasörlerini birlikte tarihli bir arşive taşı. Üyeler eski veri ve sonuçlarını da arşivlesin. Proje kopyalarını eşitleyip 2. bölümden başla. |

Arşivi çalışma klasörünün dışında tut. Üretilen ZIP’ler ve sonuç klasörleri Git tarafından yok sayılır. Projeyi Git’e göndermek bu dosyaları yedeklemez.

## 7. Hata çıkarsa ne yapacağız?

Terminalde uzun bir hata dökümü varsa en alttaki açıklamayı oku. Yardım isterken komutu, parça numarasını, varsa aday kimliğini ve hata metnini birlikte gönder.

| Mesaj veya belirti | Yapılacak işlem |
|---|---|
| Python komutu ya da bir paket bulunamadı | 1. bölümdeki ortam ve sürüm kontrollerini aynı terminalde yap. |
| `can't open file` veya `aday_siralama` bulunamadı | Terminalin `bölmeişi` içinde, `Scripts` klasörünün de onun yanında olduğunu kontrol et. Dosya adı Türkçe karakterlerle `çalıştır.py`. |
| `Bu klasöre tek bir veriN klasörü koyun` | ZIP’i aç. Doğrudan `bölmeişi` altında tek bir `veri1`, `veri2` vb. klasörü bırak. |
| `parca.json` bulunamadı | İç içe açılan klasörleri kontrol et. Dosya doğrudan `veriN/` veya `sonucN/` altında olmalı. |
| `Önce eski çıktıyı arşivleyin` | Mesajdaki yolu 6. bölüme göre taşı. Program eski çıktının üzerine yazmaz. |
| `Kod, ayar veya ortak veri farklı` | Mesajdaki dosyaları dağıtım anındaki proje kopyasıyla karşılaştır. Koşu devam ederken en yeni sürüme geçmek yerine o koşunun sürümünü kullan. |
| `Aday girdisi değişmiş` veya CSV koşuyla eşleşmiyor | İlgili klasörü arşivleyip orijinal ZIP’i yeniden aç. CSV veya JSON içeriğini elle düzeltme. |
| `Eksik` veya `beklenmeyen` | İstenen sonuç klasörünü ekle. Fazladan ZIP, kopya veya yanlış adlı klasörü dışarı taşı. |
| `koşu/parça uyuşmuyor` | Aynı numara farklı bir dağıtıma ait olabilir. Üyeden elindeki planla aynı dağıtıma ait sonucu iste. |
| `yabancı/tekrarlı`, eksik aday, `veri hatası` veya `eksik hesap` | Mesajdaki fazı, parçayı ve ID’yi incele. Girdinin ortak tablolarda karşılığı olduğunu kontrol et. Sorunu giderip ilgili parçayı tekrar hesapla. Ortak kod veya veri değişecekse tüm dağıtımı yenile. |
| `plan.json` kayıp | İlk dağıtımın planını yedekten geri getir. Yeni `bol.py` çalıştırması eski planın yerine geçmez. |

Kalkış mesafe sınırının aşılması gibi bir **kısıt ihlali** geçerli bir sonuçtur. Adayı silme. Bir fazın kaydının kaybolması veya hesabın veri hatası vermesi ise araştırılmalıdır. Birleştirme hata verirse önceki koşunun listesini yeni sonuç diye teslim etme.

## 8. Sistemi sentetik verilerle denemek

Normal dağıtımda bu adım zorunlu değil. İlk kurulumda veya ana kod değiştiğinde çalıştırabilirsin.

```sh
python test_sentetik.py
```

Test geçici bir proje kopyasında kütleleri ve ilgili kimlikleri değiştirerek 20 aday üretir. Aynı adayları önce iki ZIP halinde, sonra tek seferde gerçek faz modülleriyle çalıştırır. Eksik parça, yanlış koşu, farklı ayar, farklı kod bilgisi, eksik aday, tekrarlı aday ve veri hatası senaryolarını dener. `Beklenen ret` mesajları testin parçasıdır.

Başarılı testin sonunda şu iki satırı görmelisin.

```text
tum_adaylar_siralama.csv 20 satır, tüm alanlar eşleşti.
vlm_ilk_500_aday.csv 20 satır, tüm alanlar eşleşti.
```

Testin geçici klasörleri temizlenir. Gerçek dağıtım ve teslim dosyaları oluşturulmaz. İlk denemede 13 aday koşullu, 7 aday uygunsuz çıktı. Bu test farklı bilgisayarlardaki hız kazancını veya tam uygun aday senaryosunu doğrulamadı.

**Bakım notu.** Kalkış tasarım puanının formülü `ortak.py` içindeki `kalkis_puanlarini_yenile` fonksiyonunda da yer alır. Ana kalkış formülü veya varsayılan 20 m hedefi değişirse bu fonksiyonu güncelleyin ve karşılaştırma testini tekrarlayın.
