# Virdim başlangıç kanıtları

Kaynak revizyonu `6d454acf56ecdf42b3622a2c1b9e2d08702541f9`, Flutter
sürümü `3.47.4`. Kabul fixture'ları sentetiktir. Model kolları çalıştırılmadı.

| Görev | Kapsam | Başlangıç çıktısı |
| --- | --- | --- |
| [Türkçe aramada Arapça noktalama](search-punctuation.json) | Dil algılama | [Türkçe sorgu karma olarak algılanıyor](baseline/search-punctuation.txt) |
| [Risale okuma ağırlığı](reading-weight.json) | Grafem ağırlığı | [3.5 yerine 7.5](baseline/reading-weight.txt) |
| [Okuma yükünde Unicode satır ayracı](reading-day-whitespace.json) | 1 saf Dart hesaplama dosyası | [2 görünür karakter yerine 6](baseline/reading-day-whitespace.txt) |
| [Türkçe aramada Unicode ve sözcük eşleşmesi](turkish-search-tokens.json) | 2 yazılabilir ve 5 salt okunur dosya | [Ayrışmış harf eşleşmiyor, çok sözcüklü arama 0 sonuç veriyor](baseline/turkish-search-tokens.txt) |
| [Okuma planı önizlemesinde tarih aralığı](reading-plan-date-range.json) | 2 yazılabilir ve 5 salt okunur dosya | [Takvim ve önizleme geçersiz tarih aralığını kabul ediyor](baseline/reading-plan-date-range.txt) |

`check_baseline.py` dosyası bağımlılıkları hazırlanmış, ayrılmış bir Virdim
checkout'unda manifesti ve beklenen hata çıktısını doğrular. Test fixture'ını
geçici checkout'a yazar. Komutun üçüncü argümanı önceden var olmayan log yoludur.

```sh
python3 benchmarks/virdim/check_baseline.py \
  benchmarks/virdim/reading-day-whitespace.json /path/to/disposable-virdim /tmp/virdim-baseline.txt
```
