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
- Şans düzeyi, bilinen belgelerle sahte yazar belgelerinin yaklaşık aynı uzunlukta olduğunu da varsayar. Uzun bir metnin frekansları daha az gürültülüdür; bu yüzden göreli frekanslarda daha uzun bilinen belgeler, Q'yu kim yazmış olursa olsun puanı yükseltir, daha kısa olanlar düşürür. z-puanları üzerinde kosinüs de etkilenir ve yön özniteliklere bağlıdır: tüm karakter 3-gramlarıyla daha uzun bilinen belgeler puanı düşürür, gerçek yazarınkini de. Yalnızca en sık 2000 ya da 500 3-gram ve tek bir bilinen belgeyle ise puanı yükseltir ([tablo](#guideki-forensic-sayfasnda)). Bilinen metinleri ve sahte yazar metinlerini aynı uzunlukta parçalara bölün. Q'nun uzunluğu, benzetimde ve romanlarda ilgisiz metinlerin ortalama puanını kaydırmadı (500 ve 5000 sözcük, diğerleri 1500).

Bilinen belgenin uzunluğu sahte yazar belgelerinin ve Q'nun uzunluğundan (her biri 1500 sözcük) farklı olduğunda, başka bir yazarın metinlerinin ortalama puanı (bir bilinen belge, 16 sahte yazar belgesi, en sık 500 sözcük, şans düzeyi 0,20). Benzetimde yazar farkı yoktur (hücre başına 150 deneme); romanlar yukarıdaki İngilizce romanlardır (200 deneme):

| Bilinen belge | Veri | z-puanları üzerinde kosinüs | göreli frekanslar üzerinde kosinüs | göreli frekanslar üzerinde minmax |
|---|---|---|---|---|
| 500 sözcük | benzetim | 0,10 | 0,00 | 0,00 |
| | romanlar | 0,14 | 0,08 | 0,02 |
| 1500 sözcük | benzetim | 0,21 | 0,21 | 0,21 |
| | romanlar | 0,19 | 0,21 | 0,20 |
| 5000 sözcük | benzetim | 0,30 | 0,79 | 0,90 |
| | romanlar | 0,19 | 0,37 | 0,42 |

Aynı romanlarda tüm karakter 3-gramlarıyla (80 deneme), 1500 yerine 5000 sözcüklük bir bilinen belge bu ortalamaları sırasıyla 0,26'dan 0,12'ye, 0,22'den 0,64'e ve 0,22'den 0,77'ye götürdü. Ham sayımlar üzerinde kosinüs, göreli frekanslar üzerinde kosinüsle aynı puanları verir.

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

### GUI'deki Forensic sayfasında

Sayfa, General Impostors için iki öznitelik kümesi sunar: tüm karakter 3-gramları (varsayılan) ve en sık 500 sözcük. İkisi de kosinüsle karşılaştırılan z-puanlı göreli frekanslardır. z-puanları Q, bilinen metinler ve sahte yazar metinleri üzerinde birlikte hesaplanır.

Tablo, karakter 3-gramlarının ham sayımlarını ve z-puanlarını, sayfanın kendi işlevleriyle hesaplanmış olarak karşılaştırır. Q ve sahte yazar metinleri 1500 sözcüktür. Her hücre başka bir yazarın metinlerinin ortalama puanını, adayın metinlerinin ortalama puanını ve AUC'yi verir. İngilizce romanlar: her türden 200 deneme (5000 sözcüklük bilinen metinlerle 150), yazar başına bir sahte yazar metni. Fransızca, Almanca ve İspanyolca romanlar: 200 deneme, dört yazardan 16 sahte yazar metni.

| Romanlar | Bilinen metin × sözcük | Sahte yazar metni | Şans düzeyi | Ham sayımlar | z-puanları |
|---|---|---|---|---|---|
| İngilizce | 1 × 1500 | 16 | 0,20 | 0,19 / 0,41 / 0,68 | 0,22 / 0,56 / 0,78 |
| İngilizce | 4 × 1500 | 16 | 0,20 | 0,20 / 0,43 / 0,79 | 0,15 / 0,49 / 0,87 |
| İngilizce | 1 × 1500 | 5 | 0,25 | 0,25 / 0,46 / 0,67 | 0,29 / 0,58 / 0,73 |
| İngilizce | 4 × 1500 | 5 | 0,25 | 0,26 / 0,48 / 0,72 | 0,16 / 0,43 / 0,78 |
| İngilizce | 1 × 5000 | 16 | 0,20 | 0,61 / 0,80 / 0,69 | 0,14 / 0,46 / 0,80 |
| İngilizce | 4 × 5000 | 16 | 0,20 | 0,59 / 0,84 / 0,80 | 0,05 / 0,34 / 0,90 |
| İngilizce | 4 × 5000 | 5 | 0,25 | 0,67 / 0,86 / 0,74 | 0,02 / 0,11 / 0,74 |
| Fransızca, Almanca, İspanyolca | 1 × 1500 | 16 | 0,20 | 0,18 / 0,48 / 0,75 | 0,28 / 0,73 / 0,85 |
| Fransızca, Almanca, İspanyolca | 4 × 1500 | 16 | 0,20 | 0,20 / 0,50 / 0,82 | 0,19 / 0,64 / 0,91 |

z-puanları her satırda yazarları daha iyi ya da aynı ölçüde ayırır. İki noktaya dikkat edin:

- z-puanlı tüm karakter 3-gramlarıyla daha uzun bilinen metinler bütün puanları düşürür. 5000 sözcüklük dört bilinen metin ve yalnızca beş sahte yazar metniyle gerçek yazarlar ortalama 0,11 puan aldı; bu, şans düzeyinin altındadır. Bu durumda düşük bir puan adayın aleyhine kanıt değildir. Sayfa, bilinen metinlerin ve sahte yazar metinlerinin medyan uzunluğunu gösterir: ikisini de aynı uzunlukta parçalara bölün.
- Tek bir bilinen metinle ilgisiz metinler şans düzeyinin biraz üstünde puan aldı (Fransızca, Almanca ve İspanyolca romanlarda 0,20'ye karşı 0,28). Birden çok bilinen metinle bu düzeyin altında kaldılar.

Daha uzun bilinen metinlerin etkisi özniteliklere bağlıdır. Aşağıdaki tablo, bilinen metinler 1500 yerine 5000 sözcük olduğunda ortalama puanların nasıl değiştiğini gösterir (her türden 150 deneme, z-puanları). Her hücre başka bir yazarın metinlerini / adayın metinlerini verir. Sayfa, en sık 2000 3-gramı seçenek olarak sunmaz; API'de bunlar `CharNgramExtractor(n=3, scale="zscore", max_features=2000)` ile elde edilir. En sık 500 3-gram da benzer davranır.

| Romanlar | Bilinen metin | Sahte yazar metni | Tüm 3-gramlar | En sık 2000 3-gram | En sık 500 sözcük |
|---|---|---|---|---|---|
| İngilizce | 1 | 16 | 0,23 → 0,14 / 0,56 → 0,46 | 0,22 → 0,30 / 0,55 → 0,71 | 0,22 → 0,23 / 0,48 → 0,58 |
| İngilizce | 1 | 5 | 0,29 → 0,06 / 0,60 → 0,31 | 0,29 → 0,43 / 0,59 → 0,79 | 0,28 → 0,28 / 0,55 → 0,62 |
| İngilizce | 4 | 16 | 0,16 → 0,05 / 0,49 → 0,34 | 0,15 → 0,15 / 0,48 → 0,60 | 0,15 → 0,12 / 0,42 → 0,49 |
| İngilizce | 4 | 5 | 0,17 → 0,02 / 0,41 → 0,11 | 0,14 → 0,15 / 0,37 → 0,42 | 0,15 → 0,10 / 0,34 → 0,30 |
| Fransızca, Almanca, İspanyolca | 1 | 16 | 0,28 → 0,20 / 0,75 → 0,67 | 0,29 → 0,41 / 0,74 → 0,86 | 0,26 → 0,30 / 0,65 → 0,74 |
| Fransızca, Almanca, İspanyolca | 4 | 16 | 0,19 → 0,09 / 0,65 → 0,48 | 0,19 → 0,23 / 0,64 → 0,75 | 0,20 → 0,17 / 0,55 → 0,60 |

En sık 500 sözcükle, daha uzun bilinen metinler başka yazarların metinlerinin puanlarını en çok 0,05 değiştirdi. Tek bir bilinen metin ve yalnızca en sık 3-gramlarla bu puanlar şans düzeyinin belirgin biçimde üstüne çıktı: bu durumda yüksek bir puan adayın lehine kanıt değildir.

### Berabere durumlar

Berabere durumlar, aşağıdaki iki uygulamada da **sahte yazarlar lehine** bozulur. Q, K'ya ve bir sahte yazara eşit derecede yakınsa, yineleme kayıp olarak sayılır — adli açıdan tutucu seçim. Aralarındaki fark yaklaşık `1e-12`'yi aşmayan değerler eşit sayılır; böylece sonucu yuvarlama belirlemez. Beraberlik, aynı metin hem adayın hem de bir sahte yazarın altında bulunduğunda ortaya çıkar.

### İki uygulama

`bitig.forensic.GeneralImpostors` (bu sayfa), Q'yu sizin oluşturduğunuz öznitelik matrislerindeki tek tek sahte yazar **belgeleriyle** karşılaştırır. `bitig run` (`kind: verify`) ve Adli Laboratuvar Vakaları tarafından kullanılan `bitig.methods.imposters.GeneralImposters` ise kendi MFW uzayını kurar ve Q'yu yazar **merkezleriyle** karşılaştırır. İkisi de varsayılan olarak her yinelemede `ceil(sqrt(havuz))` sahte yazar örnekler ve [0, 1] aralığında kalibre edilmemiş bir kazanma oranı döndürür — bunu şans düzeyine göre okuyun, asla olabilirlik oranı olarak değil. İkisi de `chance` (= `1/(1+m)`) değerini raporlar. Yalnızca derlem düzeyindeki uygulamada bir `verified` bayrağı vardır; `threshold` varsayılan olarak şans ile 1'in ortasıdır ve şans düzeyini aşmalıdır (daha düşük bir değer `ValueError` verir). Puanları farklıdır; bir eşleşme testi, belirsiz olmayan durumlarda aynı sonuca vardıklarını denetler.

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
