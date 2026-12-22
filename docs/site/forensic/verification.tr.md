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

Birden çok bilinen belge varsa her yineleme Q'yu bunlardan rastgele çekilen biriyle karşılaştırır (`aggregate="single"`). Sahte yazarlar da tek tek belgelerdir; bu yüzden puanı bilinen belge sayısı belirlemez. Yazar farkı içermeyen bir benzetimde (400 deneme, 1500 sözcüklük metinler, 16 sahte yazar belgesi, yineleme başına 4, şans düzeyi 0,20) ortalama puan bir, iki, dört ve sekiz bilinen belgeyle 0,20–0,21 oldu; bu, z-puanları üzerinde kosinüs, göreli frekanslar üzerinde kosinüs ve minmax için aynıdır.

`"centroid"` ise Q'yu bilinen belgelerin ortalamasıyla karşılaştırır. Ortalama, tek bir belgeden daha az gürültülüdür; bu yüzden puan, Q'yu kim yazmış olursa olsun şans düzeyinden uzaklaşır: aynı benzetimde dört bilinen belge sırasıyla 0,06, 0,84 ve 0,94 verdi. `"nearest"` en benzer bilinen belgeyi alır ve puanı yükseltir. Birden çok bilinen belgeyle ikisi de `UserWarning` verir ve sonuçta `chance` bulunmaz.

Aynı karşılaştırma, İngilizce romanlardan 1500 sözcüklük parçalarla (61 yazar, hücre başına 300 deneme, dört bilinen belge, 16 yazardan 16 sahte yazar belgesi, en sık 500 sözcük). Her hücre önce ortalama puanı, sonra 0,6 (şans düzeyi ile 1'in ortası) ve üzerinde puan alan denemelerin oranını verir:

| Benzerlik | Q'nun yazarı | `"single"` | `"centroid"` |
|---|---|---|---|
| z-puanları üzerinde kosinüs | başka bir yazar | 0,16, %0 | 0,05, %1 |
| | aday | 0,41, %18 | 0,40, %28 |
| göreli frekanslar üzerinde kosinüs | başka bir yazar | 0,21, %1 | 0,53, %41 |
| | aday | 0,34, %11 | 0,70, %67 |
| göreli frekanslar üzerinde minmax | başka bir yazar | 0,19, %2 | 0,62, %56 |
| | aday | 0,39, %17 | 0,83, %82 |

Dört sınır kalır:

- Bilinen belge sayısı arttıkça puanlar uç değerlerden uzaklaşır, çünkü her puan bu belgelerin ortalamasını yansıtır. Yukarıdaki z-puanı ayarında 0,6 ve üzerinde puan alan gerçek yazarların oranı bir bilinen belgeyle %37 iken sekiz belgeyle %9'a düştü; oysa puan iki grubu daha iyi ayırdı (AUC 0,76 ve 0,89). Farklı sayıda bilinen belge için tek bir sabit eşik kullanmayın: kalibrasyonu, vakadakiyle aynı sayıda bilinen belge içeren denemelerle ve aynı ayarlarla yapın.
- z-puanlı öznitelikler ve `cosine` ile bilinen belgeler, z-puanlarının başlangıç noktasını adaya doğru çeker. Başka yazarların metinleri bu durumda şans düzeyinin biraz altında puan alır: yukarıdaki z-puanı ayarında bir, iki, dört ve sekiz bilinen belgeyle 0,20, 0,18, 0,16 ve 0,13.
- Şans düzeyi, sahte yazarların Q'ya aday kadar benzediğini varsayar. Sahte yazar olarak yalnızca Jay'in beş Federalist makalesi ve tek bir bilinen makale kullanıldığında, Hamilton ile Madison'dan yanlış olanın yazdığı Q makaleleri, 0,25'lik şans düzeyine karşı ortalama 0,83–0,89 puan aldı. Aynı yazardan birkaç sahte yazar belgesi de puanı yükseltir: yalnızca dört yazardan 16 parça (Fransızca, Almanca ve İspanyolca romanlar) ve tek bir bilinen belgeyle, başka yazarların metinleri 0,20'lik şans düzeyine karşı 0,23–0,28 puan aldı. Aynı türde yazan çok sayıda sahte yazar kullanın.
- Şans düzeyi, bilinen belgelerle sahte yazar belgelerinin yaklaşık aynı uzunlukta olduğunu da varsayar. Uzun bir metnin frekansları daha az gürültülüdür; bu yüzden göreli frekanslarda daha uzun bilinen belgeler, Q'yu kim yazmış olursa olsun puanı yükseltir, daha kısa olanlar düşürür. z-puanları üzerinde kosinüs daha az kayar, ama her zaman aynı yönde kaymaz. Bilinen metinleri ve sahte yazar metinlerini aynı uzunlukta parçalara bölün. Q'nun uzunluğu, benzetimde ve romanlarda ilgisiz metinlerin ortalama puanını kaydırmadı (500 ve 5000 sözcük, diğerleri 1500).

Bilinen belgenin uzunluğu sahte yazar belgelerinin ve Q'nun uzunluğundan (her biri 1500 sözcük) farklı olduğunda, başka bir yazarın metinlerinin ortalama puanı (bir bilinen belge, 16 sahte yazar belgesi, en sık 500 sözcük, şans düzeyi 0,20). Benzetimde yazar farkı yoktur (hücre başına 150 deneme); romanlar yukarıdaki İngilizce romanlardır (200 deneme):

| Bilinen belge | Veri | z-puanları üzerinde kosinüs | göreli frekanslar üzerinde kosinüs | göreli frekanslar üzerinde minmax |
|---|---|---|---|---|
| 500 sözcük | benzetim | 0,10 | 0,00 | 0,00 |
| | romanlar | 0,14 | 0,08 | 0,02 |
| 1500 sözcük | benzetim | 0,21 | 0,21 | 0,21 |
| | romanlar | 0,19 | 0,21 | 0,20 |
| 5000 sözcük | benzetim | 0,30 | 0,79 | 0,90 |
| | romanlar | 0,19 | 0,37 | 0,42 |

Aynı romanlarda karakter 3-gramlarıyla (80 deneme), 1500 yerine 5000 sözcüklük bir bilinen belge bu ortalamaları sırasıyla 0,26'dan 0,12'ye, 0,22'den 0,64'e ve 0,22'den 0,77'ye götürdü. Ham sayımlar üzerinde kosinüs, yani GUI'deki Forensic sayfasının varsayılanı, göreli frekanslar üzerinde kosinüsle aynı puanları verir: 5000 sözcükle, başka bir yazarın metinlerinin %64'ü 0,6 ve üzerinde puan aldı.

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
result.values["chance"]      # 1 / (1 + m): yazarlık sinyali yokken ortalama puan (yukarıdaki sınırlara bakın)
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
| `aggregate` | `"single"` | Birden çok bilinen belge varsa: `"single"` (her yinelemede rastgele çekilen bir belge), `"centroid"` (ortalamaları) veya `"nearest"` (en benzer olanı). Son ikisi puanı bilinen belge sayısına göre kaydırır ve `UserWarning` verir |
| `seed` | 42 | RNG seed değeri (öznitelik, sahte yazar ve bilinen belge örnekleme) |

### Berabere durumlar

Berabere durumlar **sahte yazarlar lehine** bozulur (katı `>`). Q, K'ya ve bir sahte yazara eşit derecede yakınsa, yineleme kayıp olarak sayılır — adli açıdan tutucu seçim.

### İki uygulama

`bitig.forensic.GeneralImpostors` (bu sayfa), Q'yu sizin oluşturduğunuz öznitelik matrislerindeki tek tek sahte yazar **belgeleriyle** karşılaştırır. `bitig run` (`kind: verify`) ve Adli Laboratuvar Vakaları tarafından kullanılan `bitig.methods.imposters.GeneralImposters` ise kendi MFW uzayını kurar ve Q'yu yazar **merkezleriyle** karşılaştırır. İkisi de varsayılan olarak her yinelemede `ceil(sqrt(havuz))` sahte yazar örnekler ve [0, 1] aralığında kalibre edilmemiş bir kazanma oranı döndürür — bunu şans düzeyine göre okuyun, asla olabilirlik oranı olarak değil. İkisi de `chance` (= `1/(1+m)`) değerini raporlar. Yalnızca derlem düzeyindeki uygulamada bir `verified` bayrağı vardır; `threshold` varsayılan olarak şans ile 1'in ortasıdır ve şans düzeyini aşmalıdır (daha düşük bir değer `ValueError` verir). Puanları farklıdır; bir eşleşme testi, belirsiz olmayan durumlarda aynı sonuca vardıklarını denetler.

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
