# Qwen Worker / oMLX kabul raporu — 2026-10-18

## Durum

Bellek engelinin kaynağı bulundu ve güvenli oMLX unload/load işlemiyle modelin eski süreç belleği temizlendi. Ayarlar değiştirilmedi: 78 GiB process tavanı, 32K context, MTP ve SSD PLE korundu. Temiz yüklemeden sonra doğrudan API bağlam taraması 9/9 başarılı; iki bağımsız Worker Python görevi de Qwen tarafından üretildi ve host testlerinden geçti.

B01/B02/B03/B06 gerçek görevleri çalıştırılmadı. Başlangıçtaki hatalı dosyalar bu depoda yok ve Virdim ana çalışma ağacına ya da kullanıcı verilerine erişilmedi. Bu görevler için geçici, salt okunur bir snapshot gerekiyor; bu nedenle tam performans kabulü henüz tamamlanmış sayılmaz.

## Çalışan yapılandırma ve bellek hesabı

- oMLX uygulaması: `0.7.0`, build `2987`; donanım: `96 GiB` birleşik bellek.
- `memory_guard_tier=custom`, prefill guard açık, custom tavan `78 GiB` (`83,751,862,272` byte).
- Statik tavan `94 GiB` (`100,931,731,456` byte; 96 GiB RAM eksi custom tier'ın 2 GiB statik rezervi).
- Custom tier dinamik değeri kullanıcı tavanı olan `78 GiB`; sistem belleği ölçümünden gelen dinamik bir tavan değil.
- Etkin Metal toplam kullanım tavanı `79.960 GiB` (`85,856,568,208` byte); `iogpu.wired_limit_mb=0`, bu nedenle özel sysctl tavanı yok.
- Process için nihai tavan `min(94, 78, 79.960) = 78 GiB`. Bağlayıcı bileşen custom dinamik değerdir; statik ve Metal sınırları daha yüksektir.
- API'nin model belleği alanı yüklenen engine için `72.65 GiB` tahmin raporluyor; bu, aşağıdaki process `phys_footprint` ölçümüyle aynı metrik değildir. Reload sonrası `vmmap` graphics/Metal resident değeri yaklaşık `69.4 GiB` idi.
- Hot cache üst sınırı `16 GiB`, ölçülen kullanım ve kayıt sayısı `0`. Enforcer, cache kapasitesi açık olduğu için `min(16 GiB, 0 + 512 MiB)` hesabıyla `512 MiB` scheduler rezervi ayırıyor.
- Scheduler sınırı `78 - 0.5 = 77.5 GiB`. Custom prefill headroom oranı `%95`; kabul çizgisi `77.5 × 0.95 = 73.625 GiB` (`79,054,241,792` byte). Custom hard watermark `%97` olduğundan bu daha düşük prefill çizgisi önce uygulanıyor.

**78 GiB'nin 73.62 GiB görünmesinin kesin nedeni:** `73.62 GiB` process tavanı değildir. Scheduler'ın, 512 MiB hot-cache rezervini çıkardıktan sonra kalan 77.5 GiB'nin yüzde 95'inde tuttuğu prefill kabul sınırıdır. oMLX logları bu daha düşük değeri “dynamic ceiling” diye etiketliyor; kaynak kodda ise custom tier'ın gerçek dinamik bileşeni hâlâ 78 GiB. Log biçimleyicisi `1024**3` ile böldüğü hâlde `GB` yazıyor; bu rapordaki tüm değerler byte'tan hesaplanmış **GiB** değerleridir.

Bu hesabın kaynakları kurulu pakette `process_memory_enforcer.py` içindeki `_get_ceiling_breakdown`, `_hot_cache_reserved_bytes`, `_scheduler_limit_bytes` ve `scheduler.py` içindeki `_admission_limit_bytes` fonksiyonlarıdır. Kaynak dosyalar `/Applications/oMLX.app/Contents/Resources/omlx/` altındadır.

## Bellek baskısı ve düzeltme ölçümü

İlk küçük doğrudan JSON isteği, model bellekteyken `29` prompt tokenı için HTTP 400 aldı: tahmin `74.465 GiB`, kabul sınırı `73.625 GiB`, ölçülen process kullanımı yaklaşık `72.216 GiB`. Hot cache `0` byte idi. Desteklenen hot-cache clear çağrısı `total_cleared=0`, `bytes_reclaimed=0` döndürdü; SSD cache ölçümü aynı kaldı. Diğer modeller yüklü değildi, etkin/eşzamanlı istek `0` idi.

Aynı Qwen modelini desteklenen admin unload/load uçlarıyla yeniden başlattım:

- Unload sonrası: model sayısı `0`, process fiziksel ayak izi `0.502 GiB`.
- oMLX unload kaydı: `69.76 GiB` serbest bırakıldı.
- Reload: `32.8 s`; model yeniden yüklendi, process ayak izi `69.945 GiB`.
- Önceki yükleme öncesi kullanım `72.216 GiB` idi; aynı model yeniden yüklendikten sonra yaklaşık `2.27 GiB` daha az süreç belleği kullanıldı. Bu farkın hangi eski alt tahsislere ait olduğu tek tek ayrıştırılamadı; hot cache ve idle-model tahliyesi değildi.
- Reload sonrasında MTP açık, Qwen4-Exp PLE `mmap`/SSD modunda kaldı. oMLX logu, modelin resident tam boyutunun mevcut tavana sığmadığını ve PLE'nin SSD'ye zorlandığını doğruluyor.

Temiz yükleme öncesinde aynı 7 context isteği de reddedildi. Temiz yükleme sonrası aşağıdaki isteklerin tümü HTTP 200 aldı; dönen JSON şemaya uydu. İstenen çıktı tavanı her satırda 16 token, gerçek çıktı 5 token idi. “Ölçülen tepe” admin memory endpoint'inin istek boyunca 250 ms aralıklarla örneklenen process ayak izidir.

| Prompt tokenı | Eski ayak iziyle tahmin | Yeni ölçülen tepe | Süre | HTTP / üretim |
| ---: | ---: | ---: | ---: | --- |
| 29 | 74.465 GiB | 70.595 GiB | 0.17 s | 200 / başladı |
| 98 | 74.467 GiB | 70.695 GiB | 0.46 s | 200 / başladı |
| 290 | 74.473 GiB | 70.702 GiB | 0.62 s | 200 / başladı |
| 1,058 | 74.496 GiB | 71.283 GiB | 1.30 s | 200 / başladı |
| 4,130 | 74.580 GiB | **73.303 GiB** | 4.05 s | 200 / başladı |
| 16,034 | 74.892 GiB | 72.647 GiB | 13.07 s | 200 / başladı |
| 32,034 | 75.310 GiB | 72.662 GiB | 22.53 s | 200 / başladı |

Eski tahmin sütunu, aynı isteklerin temizleme öncesi `72.216 GiB` süreç kullanımıyla loglanan prefill tahminidir; yeni başarılı yol için oMLX tahmini yanıt gövdesinde sunmadığından yeni sütun doğrudan ölçülen tepedir. 32K isteği prefill'e girdi; scheduler küçük prefill adımlarına geçip ANE bankalarını bırakma yolunu denedi ve istek tamamlandı. Yeni test grubunun en yüksek örneklenmiş kullanımı `73.303 GiB`; süreç bu grup sonunda `70.371 GiB` idi. `vmmap` süreç ömrü tepe değeri `74.5 GiB` gösterdi; bu değer eski yüklemeyi de kapsar ve yeni test grubuna atfedilemez.

Temiz yükleme sonrası aynı küçük isteğin ilk çalışması `29 + 5` token üretti; model logunda üretim `8.51 s` sürdü. Aynı istek sıcak tekrarında HTTP 200, geçerli `{"ok": true}`, `29 + 5` token ve `0.174 s` ölçüldü. Her iki durumda da hot cache `0` idi; tekrarın hızlanması resident hot-cache kullanımından gelmedi.

## Hot-cache ve SSD cache

Hot-cache clear uç noktası iki ölçümde de SSD'ye dokunmadan `0` hot entry ve `0` byte gösterdi. O yüzden bu olay, dolu hot cache'in belleği tükettiği bir vaka değildi; 512 MiB sabit scheduler rezervi kabul sınırının bir parçasıydı.

Model reload sırasında oMLX'in mevcut `ssd_cache_max_size=auto` ayarı startup quota temizliği yaptı: logda tarama `177` dosya, toplam `34.10 GiB`, GDN sidecar `19.17 GiB`; otomatik temizlik `1.54 GiB` boşaltıp `32.60 GiB` bütçeye indi. SSD cache clear uç noktası çağrılmadı. Runtime cache sayacı unload öncesi `14.924 GiB / 177 dosya`, son ölçümde `14.162 GiB / 179 dosya` gösterdi; yeni test istekleri SSD'ye cache yazdı.

## oMLX #3738 ve #4252

- **#3738:** Kurulu kaynakta `patches/moe_expert_offload.py::_forward_expert_major` içinde route tamponlarını iki kuvvetine pad edip boyutların Metal pool'da tekrar kullanılmasını sağlayan uygulama mevcut. [oMLX #3738](https://github.com/jundot/omlx/issues/3738).
- **#4252:** Kurulu kaynakta hard-pressure hot-cache küçültme ve güvenli admin hot-cache clear kodu mevcut. Ancak bu vakadaki prefill rejection/eviction loglarında hot-cache boştu; engine-pool yolu yalnızca pooled-buffer reclaim (`16 byte`) ve ANE bırakmayı denedi. Bu nedenle #4252'nin dolu hot-cache altında prefill sırasında cache'i bırakma davranışı bu model/cache durumunda canlı olarak sınanamadı. [oMLX #4252](https://github.com/jundot/omlx/pull/4252).

## Gerçek Worker ve host kabulü

İki yeni geçici Python fikstürü, Worker çağrısından önce `NotImplementedError` ile doğrulanıp başarısızdı. Qwen yalnızca izinli çözüm dosyasını değiştirdi; her görevde host `python -m unittest -q` komutu bir doğrulama turunda geçti.

| Görev | Model çağrısı | Token (prompt + çıktı) | Süre | Host sonucu |
| --- | ---: | ---: | ---: | --- |
| `parse_timeout` | 6 | 8,099 + 325 = 8,424 | 15.736 s | `validated=true`, 0 başarısız tur |
| `merge_ranges` | 6 | 8,326 + 349 = 8,675 | 15.471 s | `validated=true`, 0 başarısız tur |
| **Toplam** | **12** | **17,099** | **31.207 s** | **2/2 host kabulü** |

Worker sırasıyla bir zaman aşımı ve bir geçersiz eylem yanıtı gördü; ikisini de model geri bildirimiyle toparladı. İki görevde de `prefill_memory_retries=0`, host doğrulama hatası `0` oldu. Geçici test klasörü: `/var/folders/7m/_5y69f0n7bz7d7xf5ng3lp3c0000gn/T/qwen-worker-acceptance-az91ohbk/`.

## Testler ve kabul tablosu

- `uv run python -m unittest discover -q`: **289 test geçti** (`12.636 s`).
- `uv run python -m unittest test_qwen_agent.MacOSCommandSandboxIntegrationTests -q`: **22 macOS sandbox testi geçti** (`4.182 s`).
- Yeni gerçek model doğrudan API grubu: **9/9 üretim**, `53,731` prompt + `45` çıktı tokenı, toplam istek duvar saati `51.243 s`.
- Yeni Worker Python görevleri: **2/2** host kabulü, toplam `17,099` token ve `31.207 s`.

| Ölçüt | Eski | Temiz unload/load sonrası |
| --- | ---: | ---: |
| Prefill bellek hatası | 12/12 | Doğrudan API kabul grubunda 0/9; aynı istekler bellek temizliği öncesi 9/9 reddedildi |
| Model üretimine başlayan görev | 0/12 | Doğrudan API 9/9; Worker 2/2 |
| Başarıyla biten gerçek Worker görevi | Ölçülmemiş | 2 küçük Python görevi; B01/B02/B03/B06 bekliyor |
| Etkin prefill kabul sınırı | 73.62 GiB | 73.625 GiB (değişmedi) |
| Yeni testlerde en yüksek örneklenmiş process belleği | — | 73.303 GiB |
| Token / süre | — | Doğrudan API: 53,731 + 45 / 51.243 s; Worker: 17,099 / 31.207 s |

Tam B01/B02/B03/B06 kabulü için yalnızca bu depoda bulunmayan başlangıçtaki hatalı dosyaların güvenli, geçici snapshot'ı eksik. Bu rapor oluşturulurken `qwen-codex-worker` kaynak veya test dosyaları değiştirilmedi; mevcut yerel değişiklikler korundu. Commit, push, PR, merge veya APK üretilmedi.
