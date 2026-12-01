# 2.3 karşılaştırması — 30 Kasım 2026

Bir görev sınıfında, Flutter `samples` revizyonu `a858f4701ee4f5c6e645080d2a7eaf1005fd4743` üzerindeki tek dosyalı davranış düzeltmesi denendi. Bağımsız test dört model oturumunun her birinden önce beklenen `[7]` yerine `[7, 7]` hatasını verdi. Her başarılı hedefte test değişmeden kaldı ve başka `lib` dosyası değişmedi. Sabit test kapsamı, bütün olası girdiler için davranış eşdeğerliğini kanıtlamaz.

İlk sıra Codex-doğrudan, Claude-devir, Codex-devir, Claude-doğrudan idi. Claude çağrılarının ilkinde komut satırı ayrıştırıcısı prompt'u yanlış yorumlayıp model oturumundan önce durdu; aynı hata diğer ilk Claude çağrısında da vardı. İki girişim saklandı ve daha sonra Claude-devir, Claude-doğrudan olarak tekrarlandı. Bu nedenle aşağıdaki kabul oranında bu iki altyapı hatası da paydada; modelin fiilen başladığı dört oturumun her birinde hedef testi geçti.

| İstemci / kol | Kabul / tüm girişim | Gözlenen istemci girdi + çıktı / kabul | Önbellekten girdi | Kaydedilen süre (s) | Devralma |
|---|---:|---:|---:|---:|---|
| Codex doğrudan | 1/1 | 152.764 | 137.984 | 32,499 | Yok |
| Codex devirli | 0/1 | Ölçülemez | 164.864 | 43,029 | MCP hazırlama onay politikasında reddedildi; Codex doğrudan düzeltti |
| Claude doğrudan | 1/2 | 98.178 | 84.508 | 20,073 | Yok; bir başlangıç hatası |
| Claude devirli | 1/2 | 142.097 | 127.144 | 51,617 | Yok; bir başlangıç hatası |

Süreler bütün girişimlerin istemci süresi ile koşucunun ayrıca çalıştırdığı hedef testini toplar; bu deneyde kopya hazırlama ve başlangıç testinin duvar saati kaydedilmedi. Dolayısıyla bunlar tüm iş süresi değil, alt sınırdır. Sonraki koşularda koşucu süreyi kopya hazırlamadan başlatır. Kullanım sütunu aynı istemci oturumunun hazırlama, devir, inceleme, devralma ve kendi hedef testi dahil tüm turlarını içerir; fakat bu karşılaştırmayı dışarıdan hazırlayan ve sonradan inceleyen mevcut üst model oturumunun tokenları alınamadı. Bu yüzden tam üst model tüketimi / kabul oranı **hesaplanamaz**; tablodaki oran yalnız gözlenen istemci tokenlarıdır. Ayrı oturum maliyeti sıfır varsayılmadı. CLI ayrıştırıcısında prompt reddedilen iki girişimde model oturumu başlamadığı ham hata ve boş olay akışıyla doğrulandığından bu iki girişimin istemci tokenı sıfırdır. Kota verisi kullanılmadı.

Claude devirli koşuda worker `Qwen3.8-27B-oQ8e-mtp`, `non-thinking` profiliyle beş model çağrısında **11.801 girdi ve 245 çıktı tokenı** bildirdi; worker görevi `c08fc7784c50`, devir kimliği `cd043cbeb7554bf0a09a3d5d813e9144`. Yama incelendi, ayrı MCP işlemiyle uygulandı ve hedef test geçti. Sayaçlar [aynı deneme kaydında](results/2026-11-30-retry/favorites-idempotence-claude-qwen/result.json). Codex devirli kolda worker çağrısı başlamadı. Doğrudan devralma hedef testini geçirdi; bu kayıt hedef başarısı olarak saklandı ve Qwen kabulü 0 olarak sayıldı.

Tek örnekte Claude'un iki kolunda da kabul testi geçti, ancak gözlenen istemci tokenı devirde 43.919 daha yüksek ve kaydedilen süre daha uzundu. Codex devirli kol gerçek Qwen karşılaştırması değildir. Bir görev, bir gerçek devir ve ölçülemeyen dış üst model tüketimiyle hiçbir sınıf için varsayılan devir veya tasarruf kararı önerilemez. Ayrıca yerel model dosyasının hash'i sabitlenmediğinden model adı aynı olsa bile tekrarda ağırlık eşitliği doğrulanmış değildir.

Ham sonuçlar `results/2026-11-30/` ve `results/2026-11-30-retry/` altında; [makine özeti](results/summary.json) tüm kayıtlı girişimleri içerir. Çalışan oMLX bu deneme için mevcut ayarları değiştirilmeden başlatıldı ve sonrasında durduruldu. Claude'un host işine ait yama kanıtı kaydedildikten sonra yalnız o işe ait host geçici dizini temizlendi; deneme hedefleri inceleme için bırakıldı.

## Yönetilen Claude pilotu — 27B ve Flash-Next

İki koşu da aynı Flutter revizyonunda aynı favoriler görevini ve bağımsız kabul testini kullandı. Claude devir işini hazırlayıp çalıştırdı. Her iki yama incelemeden sonra uygulandı ve hedef testi 1/1 geçti. 27B sütunu önceki yönetilen pilota ait. Yukarıdaki 245 çıktı tokenı ayrı 2.3 koşusunda ölçüldü. [27B pilotu](../.ai-council/2026-11-30_1954/managed-pilot/RAPOR.md), [Flash-Next pilotu](../.ai-council/2026-11-30_1954/managed-pilot-flashnext/RAPOR.md).

| Ölçüm | Qwen3.8-27B-oQ8e-mtp | Qwen3.8-Flash-Next-oQ4e-mtp |
|---|---:|---:|
| Model çağrısı | 5 | 6 |
| Qwen girdi + çıktı tokenı | 11.801 + 253 | 9.898 + 248 |
| Worker süresi | 57,234 s | 21,893 s |
| Claude istemci duvar süresi | 70,638 s | 36,678 s |
| `protocol_errors` | 1 | 2 |
| `response_format_warnings` | 5 | 0 |
| Hedef kabulü | 1/1 geçti | 1/1 geçti |

Flash-Next koşusunda oMLX.app 0.7.0 build 2987 modeli PLE SSD (mmap) modunda 72,65 GiB toplam yükle açtı. Küçük, 4K ve 16K isteklerinin üçü de HTTP 200 döndü. Homebrew 0.6.3rc2 ile yapılan önceki Flash-Next denemesi ilk worker çağrısında HTTP 507 aldı. Tablodaki süreler ve tokenlar başarılı yönetilen pilot koşularına ait. [Sunucu ölçümleri](../.ai-council/2026-11-30_1954/managed-pilot-flashnext/probes-2987.jsonl).
