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

## Virdim manifestleri

`virdim/*.json` içinde her görev için Git revizyonu, yazılabilir ve salt
okunur dosyalar, kabul testi ve SHA-256 değeri, beklenen başlangıç hatası ve
`validation_loopback` tercihi bulunur. [Görevler ve başlangıç kanıtları](virdim/README.md)

`--manifest` ile hedef, belirtilen revizyondaki Git nesnelerinden oluşturulur.
Çalışma ağacındaki izlenmeyen dosyalar, uygulama varlıkları ve özel içerik
hedefe alınmaz. Saf Flutter testleri için gerekli bağımlılıklar çevrimdışı
hazırlanır ve kilitli sürüm ve kaynağa göre denetlenir. Flutter SDK sürümü de
manifestle eşleşmelidir. Worker yalnız bildirilen kaynak dosyalarını ve
salt okunur kabul testini görebilir. Doğrulayıcı geçici projenin bağımlılıklarını
okuyabilir.

```sh
.venv/bin/python benchmarks/run.py \
  --manifest benchmarks/virdim/reading-day-whitespace.json \
  --upstream-checkout /path/to/virdim-at-manifest-revision \
  --results /path/to/new-results --baseline-only
```

`--baseline-only` yalnız başlangıçtaki beklenen ürün hatasını doğrular.
Karşılaştırmalı koşu için bu bayrağı kaldırın. Gerektiğinde `--only` ile
tek kol seçin ve diğer yerel servis portları için
`--validation-loopback-deny-port PORT` bayrağını tekrarlayın. Managed
doğrulamanın oMLX portu kısıtlaması da uygulanır.

Virdim worker modeli varsayılan olarak `Qwen3.8-Flash-Next-oQ4e-mtp` ve
`--worker-model` ile değiştirilebilir. Flutter Samples kendi manifestindeki
worker modelini kullanır. Codex modeli `--codex-model` ile verilir veya
`~/.codex/config.toml` dosyasının üst düzey `model` alanından okunur.
Claude modeli `--claude-model` ile seçilir. Qwen kollarında
`--worker-checkout` varsayılanı `~/Tools/qwen-codex-worker-main` ve Git HEAD
değeri sonuca yazılır. Zaman sınırları sırasıyla `--job-timeout-seconds`
(600), `--mcp-tool-timeout-seconds` (900) ve `--client-timeout-seconds`
(1500) ile değiştirilebilir.
