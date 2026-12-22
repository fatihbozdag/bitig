# Doğrulama

Yazar doğrulama (authorship verification) tek sınıflı bir karardır: **belirli bir aday, bu sorgulanan belgeyi üretmiş midir?** Gerçek dava çalışmaları nadiren kapalı bir aday kümesi sunar; bu nedenle doğrulama — yazar tespitinin aksine — adli açıdan standart görevdir.

bitig iki tamamlayıcı doğrulayıcı sunar.

## General Impostors

*Şu durumda kullanın:* bir sorgulanan belgeniz, bir adayın bilinen belgelerinin ve diğer yazarlardan oluşan ~100+ sahte yazar havuzunun olduğu, adli açıdan standart aynı-yazar-mı-değil-mi sorusunu yanıtlamanız gereken durumlarda.
*Şu durumda kullanmayın:* sahte yazar havuzunuz yoksa veya adayın bilinen metinleri toplamda ~1000 sözcüğün altındaysa (test örneklem boyutuna bağımlı hale gelir).
*Beklenen sonuç:* `[0, 1]` aralığında bir puan; olabilirlik oranı olarak raporlamadan önce `CalibratedScorer` ile kalibrasyon yapın.

Koppel & Winter (2014). Sorgulanan belge Q, adayın bilinen belgeleri K ve diğer yazarlardan oluşan sahte yazar havuzu I verildiğinde, yinelemeli olarak:

1. Rastgele bir öznitelik alt uzayı örneklenir.
2. Havuzdan m sahte yazar örneklenir.
3. Q'nun, örneklenen herhangi bir sahte yazardan çok K'ya daha yakın olup olmadığı kontrol edilir.

Kazanan yinelemelerin oranı, [0, 1] aralığındaki doğrulama puanıdır. Q'nun örneklenen m sahte yazarın tümünü geçmesi gerekir; bu yüzden yazarlık sinyali yokken yinelemelerin yaklaşık `1/(1+m)` kadarını kazanır: bir puan 0,5'e göre değil, bu şans düzeyine göre okunmalıdır.

Bu düzey tek bir bilinen belge için geçerlidir. Birden çok bilinen belge varsa varsayılan `"centroid"`, Q'yu bunların ortalamasıyla, sahte yazar belgeleriyle ise tek tek karşılaştırır; puan, Q'yu kim yazmış olursa olsun şans düzeyinden uzaklaşır. Yazar farkı içermeyen bir benzetimde (16 sahte yazar belgesi, yineleme başına 4, şans düzeyi 0,20) dört bilinen belge ortalama puanı z-puanları üzerinde kosinüs ile 0,08, göreli frekanslar üzerinde kosinüs ile 0,76, minmax ile 0,89 oldu. Kalibrasyonu, vakadakiyle aynı sayıda bilinen belge içeren denemelerle ve aynı ayarlarla yapın.

```python
from bitig.features import MFWExtractor
from bitig.forensic import GeneralImpostors

# Q, K ve sahte yazarların ortak bir sözcük dağarcığı paylaşması için
# birleştirilmiş derlem üzerinde öznitelikler oluşturulur.
fm = MFWExtractor(n=200, scale="zscore", lowercase=True).fit_transform(pooled_corpus)
# slice_by_ids bitig'in parçası değildir: seçilen satırlarla bir FeatureMatrix döndüren
# küçük bir yardımcı yazın (PAN-CLEF öğreticisindeki slice_fm'e bakın).
q_fm      = slice_by_ids(fm, ["questioned"])
known_fm  = slice_by_ids(fm, known_doc_ids)
impostors = slice_by_ids(fm, impostor_doc_ids)

gi = GeneralImpostors(n_iterations=100, feature_subsample_rate=0.5, seed=42)
result = gi.verify(questioned=q_fm, known=known_fm, impostors=impostors)
result.values["score"]       # [0, 1] aralığında
result.values["wins"]        # ham kazanma sayısı
```

Bir öznitelik matrisi NaN ya da sonsuz değer içeriyorsa `verify` `ValueError` verir. Bilinen bir belge ya da bir sahte yazar belgesi Q ile aynı öznitelik vektörüne sahipse `UserWarning` verir: ikisi aynı metinse puanın anlamı yoktur.

### Parametreler

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `n_iterations` | 100 | Rastgele alt uzay + sahte yazar örnekleme yineleme sayısı |
| `feature_subsample_rate` | 0.5 | Her yinelemede örneklenen öznitelik oranı |
| `impostor_sample_size` | `ceil(sqrt(pool_size))` | Yineleme başına sahte yazar sayısı — büyük havuzların testi önemsizleştirmemesi için alt-doğrusal ölçeklenir |
| `similarity` | `"cosine"` | `"cosine"` (gerçek değerli) veya `"minmax"` (yalnızca negatif olmayan öznitelikler) |
| `aggregate` | `"centroid"` | `"centroid"` (K'nın ortalaması) veya `"nearest"` (en benzer bilinen belge; adaya her yinelemede k şanstan en iyisini verir, bu yüzden puanları aynı yazar yönünde yanlı kılar — aynı ayarda kalibre edin) |
| `seed` | 42 | RNG seed değeri (öznitelik + sahte yazar örnekleme) |

### Berabere durumlar

Berabere durumlar **sahte yazarlar lehine** bozulur (katı `>`). Q, K'ya ve bir sahte yazara eşit derecede yakınsa, yineleme kayıp olarak sayılır — adli açıdan tutucu seçim.

### İki uygulama

`bitig.forensic.GeneralImpostors` (bu sayfa), Q'yu sizin oluşturduğunuz öznitelik matrislerindeki tek tek sahte yazar **belgeleriyle** karşılaştırır. `bitig run` (`kind: verify`) ve Adli Laboratuvar Vakaları tarafından kullanılan `bitig.methods.imposters.GeneralImposters` ise kendi MFW uzayını kurar ve Q'yu yazar **merkezleriyle** karşılaştırır. İkisi de varsayılan olarak her yinelemede `ceil(sqrt(havuz))` sahte yazar örnekler ve [0, 1] aralığında kalibre edilmemiş bir kazanma oranı döndürür — bunu şans düzeyine göre okuyun, asla olabilirlik oranı olarak değil. Yalnızca derlem düzeyindeki uygulama `chance` (= `1/(1+m)`) değerini ve bir `verified` bayrağını raporlar; `threshold` varsayılan olarak şans ile 1'in ortasıdır ve şans düzeyini aşmalıdır (daha düşük bir değer `ValueError` verir). Puanları farklıdır; bir eşleşme testi, belirsiz olmayan durumlarda aynı sonuca vardıklarını denetler.

Derlem düzeyindeki uygulamada bir yinelemenin bütün merkezleri aynı sayıda belgeden kurulur. Yazarların eğitim belgesi sayıları farklıysa her yineleme, aday ve örneklenen her sahte yazar için, aralarındaki en küçük belge sayısı kadar belge çeker; `cosine` uzaklığını da çekilen belgelerin ortalamasından ölçer. Uygulama bu durumda bir `UserWarning` verir ve sonuca iki değer ekler: `training_documents_per_author` (belge sayıları) ve `documents_drawn_per_author` (yinelemeler boyunca `min` ve `max`; çünkü sayı, hangi sahte yazarların örneklendiğine bağlıdır). Dışarıda kalan belgeler testin gücünü azaltır, özellikle bir yazarın tek belgesi olduğunda. Fransızca, Almanca ve İspanyolca romanlardan 1500 sözcüklük parçalarla, dört sahte yazar ve `burrows` ile gerçek yazar, yazar başına dört belgeyle 240 denemenin 143'ünde, aday için sekiz ve her sahte yazar için bir belgeyle 240 denemenin 39'unda doğrulandı. Her yazar için birkaç belge sağlayın.

`chance`, ilgisiz metinlerin ortalamasıdır, bir üst sınır değildir. Yinelemeler aynı az sayıda belgeyi yeniden kullandığından tek tek puanlar geniş bir aralıkta değişir: yazar başına dört belgeyle varsayılan eşik, hem bu romanlarda hem de yazar farkı içermeyen yapay metinlerde ilgisiz yazarların %8–18'ini doğruladı (`burrows` ve `cosine`). `verified` değerini %5 düzeyinde bir test olarak değil, bir ön eleme aracı olarak okuyun.

Derlem düzeyindeki uygulama, derlemde bulunmayan `target_ids` için `ValueError` verir.

## Unmasking

*Şu durumda kullanın:* iki uzun metniniz (her biri en az 5.000, tercihen 10.000 ya da daha çok sözcük) ve karşılaştırma için benzer tür ve uzunlukta, yazarı bilinen aynı-yazar ve farklı-yazar çiftleriniz varsa.
*Şu durumda kullanmayın:* metinlerden biri kısaysa ya da karşılaştırma çiftiniz yoksa. Başka yazarlardan metinleriniz varsa bunları kullanan bir yöntemle başlayın, Unmasking'i ikinci görüş olarak alın.
*Beklenen sonuç:* `accuracy_mean`: en ayırt edici öznitelikler kaldırılırken iki metnin parçalarının birbirinden ayrılma doğruluğunun ortalaması. **Düşük değer, aynı yazara daha çok benzer demektir.** Bu bir hüküm değildir ve bitig bunun için bir eşik vermez.

Koppel & Schler (2004), Koppel, Schler & Bonchek-Dokow (2007) sürümüyle. Sorgulanan metin Q ve bilinen metin K, 500 sözcüklük parçalara bölünür. Ardından:

1. **Dengeleme.** Bir tarafta daha çok parça varsa fazlası rastgele atılır; böylece iki tarafın parça sayısı eşit olur. Bu 5 kez yapılır ve sonuçların ortalaması alınır.
2. **Çapraz doğrulama katlarında eğitme ve ölçme.** Her katta doğrusal bir SVM, Q parçalarını K parçalarından ayırmayı öğrenir; doğruluğu dışarıda tutulan parçalarda ölçülür.
3. **Kaldırma.** Q'ya en güçlü işaret eden 3 ve K'ya en güçlü işaret eden 3 öznitelik kaldırılır; seçimi o katın, dışarıda tutulan parçalar olmadan eğitilmiş SVM'i belirler. 2. ve 3. adım 10 tur yinelenir.

Sözcük listesi ve ölçekleme, her çekilişte bir kez, çekilişin bütün parçaları üzerinde ve Q/K etiketleri kullanılmadan oluşturulur.

Eğrinin 11 noktası vardır: biri kaldırmadan önce, biri de her turdan sonra. Metinlerin uzunluğu ne olursa olsun rastgele tahmin yaklaşık %50 verir.

```python
from bitig.features import MFWExtractor
from bitig.forensic import Unmasking

result = Unmasking(seed=42).verify(
    questioned=questioned_text,            # str, Document veya Corpus
    known=known_text,
    extractor=MFWExtractor(n=250, scale="zscore", lowercase=True),
)
result.values["accuracy_mean"]     # ana puan: düşük = aynı yazara daha çok benzer
result.values["accuracy_curve"]    # list[float], uzunluk n_rounds + 1
result.values["warnings"]          # list[str], uyarı yoksa boş
```

### Sonucun okunması

| Değer | Anlamı |
|---|---|
| `accuracy_mean` | Eğrinin ortalaması. Bilinen çiftlerin aynı değeriyle karşılaştırın. |
| `accuracy_curve` | Kaldırmadan önceki ve her turdan sonraki çapraz doğrulama doğruluğu. |
| `accuracy_initial`, `accuracy_final`, `accuracy_drop` | İlk nokta, son nokta ve farkları. Düşüş yalnızca betimleyicidir: büyük bir düşüş aynı yazar anlamına gelmez. |
| `curve_sd_over_resamples` | Eğrinin her noktasının 5 dengeli çekiliş arasında ne kadar değiştiği. |
| `n_rounds_measured` | Doğruluğu ölçülen tur sayısı. Öznitelikler biterse eğri orada durur. |
| `n_q_words`, `n_k_words`, `n_q_chunks`, `n_k_chunks`, `n_chunks_used_per_side` | İki tarafın büyüklüğü ve her tarafın bir çekilişe verdiği parça sayısı. |
| `elimination_counts` | Her tur için, her özniteliğin kat modellerinin (10 kat × 5 çekiliş) kaçında kaldırıldığı. |
| `warnings` | Uzunluk, kısa belgeler ya da biten öznitelikler hakkındaki uyarılar. |

Aynı yazarın metinlerinin %50'ye düşmesini beklemeyin. İngilizce romanlarla yapılan bir sınamada (aşağıda), taraf başına 10.000 sözcükte bir yazarın iki kitabı için ortalama eğri %98'den %86'ya, iki ayrı yazar için %100'den %95'e indi. Aynı-yazar çiftlerinin yalnızca %1'i herhangi bir turda %60'a ulaştı.

### Metinler ne kadar uzun olmalı

Kural kısa olan taraf için geçerlidir.

| Kısa taraf | `verify` ne yapar |
|---|---|
| 5.000 sözcükten az | `ValueError` verir. `allow_short=True` yine de çalıştırır ve bunu sonuca kaydeder. |
| 5.000–9.999 sözcük | Bir `UserWarning` ile çalışır; uyarı `warnings` içinde de saklanır: yalnızca keşif amaçlıdır. |
| 10.000 sözcük ya da daha çok | Uyarısız çalışır. |

5.000 sınırı bir takdirdir, keskin bir kırılma noktası değildir: 3.000 ve 5.000 sözcük yaklaşık aynı sonucu verdi. Sayılar, İngilizce roman yazan 31 yazarla yapılan bir sınamadan gelir: aynı yazardan 93, farklı yazarlardan 186 kitap çifti. AUC, aynı-yazar çiftinin daha düşük puan alma olasılığıdır: 0,5 rastgele tahmin, 1 kusursuzdur. Ayraç içindekiler %95 aralıklarıdır.

| Taraf başına sözcük | `accuracy_mean` AUC | `accuracy_drop` AUC |
|---|---|---|
| 1.500 / 1.500 | 0,68 (0,61–0,76) | 0,56 |
| 3.000 / 3.000 | 0,74 (0,65–0,83) | 0,66 |
| 5.000 / 5.000 | 0,73 (0,65–0,80) | 0,69 |
| 10.000 / 10.000 | 0,83 (0,78–0,89) | 0,79 |
| 20.000 / 20.000 | 0,90 (0,85–0,94) | 0,86 |
| 3.000 / 30.000 | 0,79 (0,72–0,86) | 0,64 |
| 5.000 / 50.000 | 0,82 (0,75–0,89) | 0,74 |
| 10.000 / 50.000 | 0,92 (0,87–0,96) | 0,88 |

Eşik, aynı uzunlukta başka yazarların romanlarıyla belirlendiğinde iki hata oranının ortalaması taraf başına 5.000 sözcükte %32, 10.000'de %27, 20.000'de %18 oldu. Aynı çiftlerde, başka romanları referans derlem olarak kullanan kosinüs Delta her uzunlukta daha yüksek AUC verdi (taraf başına 5.000 sözcükte 0,87, 10.000'de 0,91, 20.000'de 0,93). General Impostors karşılaştırılmadı.

### Karşılaştırma çiftleri

Bir eşik, bir türden ötekine taşınmaz. Romanlardan öğrenilen eşikler, yaklaşık 4.000 sözcüklük 105 Hamilton/Madison çiftinin %82'sine, yaklaşık 8.000 sözcüklük 36 çiftin %89'una "aynı yazar" dedi. Bir puanı okumak için:

1. Vakanızın türünde, döneminde ve uzunluğunda, her birinin en az iki metni olan birkaç yazardan metin toplayın. Bunları Q ve K'nın uzunluklarına kesin.
2. `verify` yöntemini aynı ayarlar ve aynı çıkarıcıyla aynı-yazar ve farklı-yazar çiftlerinde çalıştırın.
3. Vakanızın puanının bunların arasında nereye düştüğüne bakın ya da puanı [`CalibratedScorer`](calibration.md#calibratedscorer) ile olabilirlik oranına çevirin. `1 - accuracy_mean` verin; böylece yüksek değer aynı yazara daha çok benzer demek olur.

```python
from bitig.forensic import CalibratedScorer

scores = [1 - r.values["accuracy_mean"] for r in comparison_results]
scorer = CalibratedScorer(method="platt").fit(scores, labels)   # 1 = aynı yazar, 0 = farklı
scorer.predict_log_lr([1 - result.values["accuracy_mean"]])
```

### Ayarlar

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `chunk_size` | 500 | Parça başına sözcük. 250 de bir seçenektir; vaka ve karşılaştırma çiftleri için aynı değeri kullanın. |
| `n_rounds` | 10 | Eleme turu sayısı |
| `n_eliminate` | 3 | Her turda taraf başına kaldırılan öznitelik |
| `n_folds` | 10 | Çapraz doğrulama katı; taraf başına parça sayısı daha küçükse ona indirilir |
| `n_resamples` | 5 | Ortalaması alınan dengeli çekiliş sayısı |
| `min_chunks_per_class` | 3 | Her tarafta gereken en az parça |
| `allow_short` | `False` | Kısa tarafta 5.000'den az sözcükle de çalıştır |
| `seed` | 42 | Çekilişlerin ve katların seed değeri |

Yayımlandığı gibi 250 öznitelik ve bunları ölçekleyen bir çıkarıcı (`scale="zscore"` gibi) kullanın. Binlerce öznitelik varken tur başına altı tanesini kaldırmak pek bir şey değiştirmez. Verdiğiniz çıkarıcı kopyalanır ve her çekilişte yeniden uydurulur; kendisi değişmez. Bir `Corpus` içindeki her belge ayrı parçalanır; bu yüzden `chunk_size` değerinden kısa bir belge tek bir kısa parça olur. Kısa parçalar puanı düşürme eğilimindedir, bu da "aynı yazar" gibi görünür; `verify` bu durumda uyarır. Taraf başına 10.000 sözcüklük 15 aynı-yazar ve 15 farklı-yazar roman çiftinde ortalama puanlar, her taraf tek metin olduğunda 0,92 ve 0,98, her taraf 100 sözcüklük 100 belgeye bölündüğünde 0,81 ve 0,88 oldu. Kısa metinleri önce tek bir belgede birleştirin.

Değerlerinde `eliminated_per_round` bulunan sonuçlar daha önceki bir işlemden gelir. Bunlarda `procedure` parametresi (şimdi `"ks2007"`) yoktur; sayıları yenileriyle karşılaştırılmamalı, birlikte kalibre edilmemelidir.

`FunctionWordExtractor` gibi dile bağlı çıkarıcılar `Corpus` girdilerinin dilini kullanır. Farklı dillerde iki derlem `ValueError` verir. Düz metinler ve `Document` nesneleri dil bilgisi taşımaz; girdilerin hiçbiri `Corpus` değilse İngilizce kullanılır. Başka bir dildeki metinler için `Corpus(documents=[...], language="tr")` verin.

### Hangisi seçilmeli

| Durum | Seçim |
|---|---|
| Metinlerden biri 5.000 sözcükten kısa | `GeneralImpostors`. Unmasking böyle metinleri varsayılan olarak reddeder. |
| Başka yazarlardan metinler var | Bunları kullanan bir yöntem. 10.000 sözcük ve üzeri metinlerde ikinci görüş olarak Unmasking'i ekleyin. |
| İki uzun metin var, sahte yazar havuzu yok | Aynı tür ve uzunlukta bilinen çiftlerle karşılaştırılarak okunan `Unmasking`. |
| Kanıtsal rapor oluşturma | Her yöntemi `CalibratedScorer` ile kalibre edin. Her yöntemin sonucunu ayrı raporlayın; puanlarının ortalamasını almayın. |

## Referans

::: bitig.forensic.verify.GeneralImpostors
    options:
      show_root_full_path: false

::: bitig.forensic.unmasking.Unmasking
    options:
      show_root_full_path: false
