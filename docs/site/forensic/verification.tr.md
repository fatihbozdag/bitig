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

*Şu durumda kullanın:* uzun düz yazı adaylarınız (roman bölümleri, uzun denemeler, blog arşivleri) varsa ve dağılım varsayımına dayanmayan bir doğrulama istiyorsanız — doğruluk düşüş eğrisi başlı başına yorumlanabilir bir kanıttır.
*Şu durumda kullanmayın:* belgeleriniz kısa ise (her taraf için <~1500 sözcük) — Unmasking, çapraz doğrulamayı anlamlı biçimde çalıştırmak için yeterli parçaya ihtiyaç duyar.
*Beklenen sonuç:* eleme turları boyunca bir doğruluk eğrisi; aynı yazara ait çiftler dik düşüş gösterir, farklı yazara ait çiftlerde doğruluk yüksek kalır (küçük düşüş).

Koppel & Schler (2004). Dağılım varsayımına dayanmayan, uzun metin doğrulama yöntemi. Q ve K, sözcük pencereleri halinde parçalanır; ardından yinelemeli olarak:

1. Q parçalarını K parçalarından ayırt etmek için ikili sınıflandırıcı eğitilir.
2. CV doğruluğu ölçülür.
3. **Q için en ayrıştırıcı** ve **K için en ayrıştırıcı** üst-N öznitelik kaldırılır (Koppel & Schler'e göre tur başına 2 × N).
4. Tekrarlanır.

Aynı yazara ait belgeler stilistik olarak benzerdir: birkaç yüzeysel fark kaldırıldığında sınıflandırıcı hızla çöker (büyük düşüş). Farklı yazara ait belgeler ayrıştırıcı öznitelik vermeyi sürdürür, bu nedenle doğruluk yüksek kalır (küçük düşüş).

```python
from bitig.features import MFWExtractor
from bitig.forensic import Unmasking

unmasking = Unmasking(chunk_size=500, n_rounds=10, n_eliminate=3, seed=42)
result = unmasking.verify(
    questioned=questioned_text,            # str, Document veya Corpus
    known=known_text,
    extractor=MFWExtractor(n=200, scale="zscore", lowercase=True),
)
result.values["accuracy_curve"]    # list[float], uzunluk n_rounds
result.values["accuracy_drop"]     # skaler özet (curve[0] - curve[-1])
result.values["eliminated_per_round"]   # denetlenebilir tur başına öznitelik kaldırma
```

`FunctionWordExtractor` gibi dile bağlı çıkarıcılar `Corpus` girdilerinin dilini kullanır. Farklı dillerde iki derlem `ValueError` verir. Düz metinler ve `Document` nesneleri dil bilgisi taşımaz; girdilerin hiçbiri `Corpus` değilse İngilizce kullanılır. Başka bir dildeki metinler için `Corpus(documents=[...], language="tr")` verin.

### Hangisi seçilmeli

| Durum | Seçim |
|---|---|
| Kısa CMC / tehdit metinleri (toplam < ~2000 sözcük) | `GeneralImpostors`. Unmasking, CV'yi anlamlı biçimde çalıştırmak için her tarafta daha fazla metne ihtiyaç duyar. |
| Uzun düz yazı (roman, deneme, blog arşivi) | `Unmasking` — doğruluk düşüş eğrisi doğrudan yorumlanabilir. İkinci görüş olarak GI ile birleştirin. |
| Kanıtsal rapor oluşturma | Her ikisini çalıştırın ve her ikisini `CalibratedScorer` ile kalibre edin. Her yöntemin sonucunu ayrı raporlayın; puanlarının ortalamasını almayın. |

## Referans

::: bitig.forensic.verify.GeneralImpostors
    options:
      show_root_full_path: false

::: bitig.forensic.unmasking.Unmasking
    options:
      show_root_full_path: false
