# Karşılaştırmalı deney

`manifest.json` sabit görevi, kaynak revizyonunu, bağımsız test hash'ini, istemci/worker model adlarını ve worker kaynak hash'lerini tanımlar. `tasks/favorites_test.dart` hedef uygulamadan bağımsız kabul testidir. Model artifact dosyasının hash'i sabitlenmediğinden aynı model adı tek başına birebir ağırlık garantisi vermez.

Koşucu, önceki Flutter pilotunda hazırlanmış çevrimdışı proje kopyasını kullanır; `lib`, pubspec dosyaları ve yerel vendor bağımlılıklarının birleşik hash'i manifestte doğrulanır. `.dart_tool` ve `build` çalışma çıktılarıdır; ilgili Flutter SDK ve önbelleği aynı şekilde hazırlanmalıdır. Önceki hazırlık tarifi ve koşulları [pilot raporunda](../.ai-council/2026-11-30_1954/managed-pilot/RAPOR.md) bulunur. Yalnızca aynı testin istenen ürün hatasıyla başarısız olduğu başlangıçta denemeye devam edilir. Koşucu her kol için yeni geçici proje açar; bu kopyaları otomatik silmez. Yeni bir sonuç dizini seçin; mevcut deneme dizinlerinin üzerine yazılmaz.

```sh
.venv/bin/python benchmarks/run.py \
  --upstream-checkout /path/to/flutter-samples \
  --prepared-project /path/to/offline/testing_app \
  --results benchmarks/results/YENI-KOSU
.venv/bin/python benchmarks/summarize.py benchmarks/results/YENI-KOSU
.venv/bin/python -m unittest discover -s benchmarks -p 'test_*.py' -q
```

Çalışan yerel oMLX ve ilgili istemci oturumları önkoşuldur; koşucu sunucuyu başlatmaz, onay politikasını değiştirmez. `--only` belirli bir kolu tekrarlamaya yarar; tekrar ayrı sonuç dizinine yazılmalı ve özet bütün dizinleri almalıdır. Her sonuçta deneme kimliği, ham istemci olayları, başlangıç ve hedef testleri, hedef yaması, istemci kullanımı ve varsa MCP sonucundan alınmış worker iş kimliği/sayaçları saklanır. Kullanım yoksa `null` kalır. Claude'un önbellek oluşturma ve okuma girdileri üst model girdisine bir kez eklenir; Codex'in önbellekli girdisi zaten toplam girdinin içindedir. Worker tokenları üst model toplamına eklenmez. Özet tüm kayıtlı girişimleri toplar ve sıfır kabul veya eksik sayaçta oranı `null` bırakır.

Koşucu yalnız istemci süreci tarafından bildirilen tokenları ölçer. Deneyi hazırlayan veya sonuçları sonradan inceleyen ayrı bir üst model oturumu varsa onun kullanımını sağlamadan çıkan oran **tam iş maliyeti değildir**. Kota veya abonelik verisi kullanılmaz. Bu koşunun özel sınırlamaları ve sonuçları [raporda](RESULTS.md) açıklanır.
