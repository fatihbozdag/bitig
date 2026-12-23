# Konudan bağımsız öznitelikler

*Şu durumda kullanın:* sorguladığınız ve bilinen belgeler farklı konularda olabilir — konuyu sızdırmadan stili yakalayan özniteliklere ihtiyaç duyarsınız.
*Şu durumda kullanmayın:* konu sorunun bir parçasıysa (örneğin, iki belgenin içerik paylaşması *gereken* bir intihal kontrolü). Bu durumda normal öznitelikleri kullanın.
*Beklenen sonuç:* içerik sözcüğü sinyalinin büyük bölümünü atar; işlev sözcüğü, morfoloji ve noktalama kalıplarını korur.

`bitig.forensic` altında iki teknik bulunur: Sapkota karakter n-gram *kategorilendirmesi* ve Stamatatos *bozunumu*. Her ikisi de herhangi bir aşağı akış doğrulayıcısıyla birleştirilebilir.

Konu geçişleri, klasik stilometrinin gerçek adli veriler üzerindeki en yaygın başarısızlık nedenidir. Bir şüphelinin tehdit mektubu ile kişisel e-postası tipik olarak farklı konulardadır; ancak muhtemelen aynı yazara aittir. Bu durumda filtrelenmemiş karakter n-gram ve sözcük n-gram öznitelikleri konu tespitine dönüşür.

bitig iki tamamlayıcı araç sunar.

## Sapkota karakter n-gram kategorileri

*Şu durumda kullanın:* doğrulama için karakter n-gram öznitelikleri istiyorsunuz ancak konuya duyarlı tam sözcük n-gramlarını çıkarmanız gerekiyor — yalnızca ekler, noktalama komşusu ve boşluk komşusu kategorileri tutulur.
*Şu durumda kullanmayın:* ek filtreleme öznitelik uzayını ~500 boyutun altına düşürecek kadar küçük bir derlem söz konusuysa.
*Beklenen sonuç:* yalnızca seçilen kategorileri içeren yoğun bir sayım matrisi (varsayılan olarak ölçeklenmemiş, `scale="none"`). Varsayılan `categories=None` **yedi kategorinin tümünü** tutar, yani hiçbir şeyi filtrelemez; konu geçişli alt küme için `("prefix", "suffix", "punct")` değerini açıkça verin.

`CategorizedCharNgramExtractor`, her karakter n-gram **oluşumunu** (yalnızca dizgiyi değil) kaynak metindeki konumuna göre sınıflandırır. Öznitelik sütunları `<ngram>|<category>` biçiminde adlandırılır; bu sayede `the|whole_word` ve `the|prefix` ayrı kanallar olur — açık ve denetlenebilir.

Yedi kategori:

| Kategori | Açıklama |
|---|---|
| `prefix` | sözcük başında başlar, sözcüğün içinde biter (ör., "there" içindeki "the") |
| `suffix` | sözcüğün içinde başlar, sözcük sonunda biter (ör., "running" içindeki "ing") |
| `whole_word` | tam olarak bir sözcük, her iki uçta sınır |
| `mid_word` | tek bir sözcüğün tamamen içinde |
| `multi_word` | başka karakterlerin arasında boşluk içeriyor (ör., "the cat" içindeki "e c") |
| `punct` | herhangi bir noktalama karakteri içeriyor |
| `space` | yalnızca başında ya da sonunda boşluk var |

Bir sözcük boşlukta, noktalamada ya da belgenin ucunda başlar ve biter. Bu yüzden "ing", "running," içinde `suffix`, "the" ise "(there" içinde `prefix` olur. İki harf arasındaki kesme işareti ya da tire sözcüğe aittir: "don't" içindeki "don" `prefix`, "old-fashioned" içindeki "fas" `mid_word` olur. Aynı kural Türkçedeki kesme işareti için de geçerlidir: "Ankara'dan" içindeki "dan" `suffix`, "ara" ise `mid_word` olur. Rakamın yanında ikisi de sınırdır. Her boşluk türü sayılır; iki sözcük arasındaki satır sonu, sekme ya da bölünmez boşluk da normal boşluk gibi `multi_word` verir. N-gramların kendileri yine ayrı özniteliklerdir ("e", satır sonu, "i" ile "e i" aynı değildir); bu yüzden bütün metinlerde satırları aynı biçimde bölün ya da hepsinde satır sonlarını kaldırın. Aksanın ayrı bir karakter olduğu ayrıştırılmış metinde (NFD), aksan içeren n-gramlar `punct` olarak etiketlenir: metinleri önce NFC'ye normalleştirin.

Tanımlar Sapkota et al. (2015) çalışmasını izler; farklar şunlardır:

- Makalede on kategori vardır. bitig, makalenin space-prefix ve space-suffix n-gramlarını (başında ya da sonunda boşluk) `space` içinde, beg-punct, mid-punct ve end-punct n-gramlarını `punct` içinde toplar.
- Makaledeki örnek "old-fashioned" sözcüğünü tireden böler: "old" tam sözcük, "fas" ön ektir. bitig'de bunlar `prefix` ve `mid_word` olur.
- Makale yalnızca eğitim belgelerinde en az beş kez geçen 3-gramları kullandı; bitig hepsini tutar.

Makalede **ek + punct** n-gramları, hem aynı konuda hem de konular arasında, tüm n-gramlar kadar iyi ya da onlardan daha iyi sonuç verdi. Makalenin ek grubu space-prefix ve space-suffix kategorilerini de içerir; bu yüzden tam küme `("prefix", "suffix", "space", "punct")` olur. Aşağıdaki örnek `space` kategorisini dışarıda bırakır. İki küme de varsayılan değildir: açıkça istemeniz gerekir.

```python
from bitig.forensic import CategorizedCharNgramExtractor

extractor = CategorizedCharNgramExtractor(
    n=3,
    categories=("prefix", "suffix", "punct"),  # konudan bağımsız alt küme
    scale="zscore",
    lowercase=True,
)
fm = extractor.fit_transform(corpus)
```

## Stamatatos bozunumu

*Şu durumda kullanın:* içerik sözcüklerini yer tutucu ile değiştirerek agresif konu kaldırma istiyorsunuz — işlev sözcükleri, noktalama ve (DV-MA modunda) sözcük uzunluğu korunur.
*Şu durumda kullanmayın:* aşağı akışta herhangi bir içerik sözcüğü sinyaline ihtiyaç duyuyorsanız (örn., ayırt edici sözcük dağarcığı üzerinde Zeta).
*Beklenen sonuç:* mevcut herhangi bir çıkarıcıya geçirdiğiniz yeni bir `Corpus` nesnesi. Her iki mod da işlev-sözcük listesinde olmayan her sözcüğü maskeler; `"dv_ma"` (varsayılan) maskelenen sözcüğün uzunluğunu korur, `"dv_sa"` onu tek bir `*`'a indirger. Hiçbir mod POS etiketlerine bakmaz.

`distort_corpus`, **içeriği** maskelerken **stili** korumak için belgeler üzerinde ön işlem uygular: işlev sözcükleri (function words), noktalama, rakamlar ve boşluk karakterleri aynen bırakılır; içerik sözcüklerinin karakterleri değiştirilir.

### İki mod

Her ikisi de Stamatatos (2017)'den gelir. bitig makaleden iki noktada ayrılır: rakamlar olduğu gibi bırakılır (makale bunları `#` ile maskeler) ve korunan sözcükler, bir referans derlemin en sık k sözcüğü yerine derlem dili (`en`, `tr`, `de`, `es`, `fr`) için yerleşik bir işlev-sözcük listesidir.

**DV-MA** (*Bozunum Görünümü — Çoklu Yıldız*): her içerik-sözcük karakteri → `*`. Uzunluk korunur — morfolojik alışkanlıklar (tipik sözcük uzunlukları) görünür kalır. Ayrık (decomposed) aksanlar önce birleştirilir; böylece bir sözcük, aksanları nasıl saklanmış olursa olsun aynı sayılır.

**DV-SA** (*Bozunum Görünümü — Tek Yıldız*): her içerik sözcüğü → tek `*`. Agresif; yalnızca işlev-sözcük ve noktalama deseni hayatta kalır.

```python
from bitig.forensic import distort_corpus
from bitig import MFWExtractor

distorted = distort_corpus(corpus, mode="dv_ma")

# Aşağı akış çıkarıcıları bozulmuş metni görür — konu sinyali maskelenir.
fm = MFWExtractor(n=200, scale="zscore").fit_transform(distorted)
```

### Kısaltmalar

Yaygın İngilizce kısaltmalar (`don't`, `it's`, `we'll`, `they've`, …) yerleşik işlev-sözcük listesindedir ve olduğu gibi kalır. `o'clock` ve kesme işareti içeren diğer içerik sözcükleri, parçalara ayrılmak yerine tek bir bitişik dize olarak maskelenir (ör., `*******`).

Fransızcada ünlüsü düşmüş işlev sözcükleri (`l'`, `d'`, `qu'`, `jusqu'`, …) açıkta kalır ve ardından gelen sözcük, `FunctionWordExtractor`'da olduğu gibi ayrı ele alınır: `l'homme qu'il a vu`, DV-MA modunda `l'***** qu'il a **` olur.

Düz (`'`) ve tipografik (`’`, U+2019) kesme işareti aynı biçimde tanınır; çıktı, metindeki işareti korur. Bu nedenle çıktının karakter n-gramları ikisini yine ayırt eder. Metinleriniz bunları yayıma hazırlama nedeniyle karışık kullanıyorsa önce hepsinde `’` yerine `'` koyun.

### Özel işlev-sözcük listesi

```python
distorted = distort_corpus(
    corpus,
    mode="dv_ma",
    function_words={"the", "a", "of", "to", "and"},   # minimal durdurma listesi
)
```

Paketlenmiş İngilizce liste *upon*, *may*, *might*, *one*, *also* ve başka yaygın işlev sözcüklerini içermez; bozunum bunları içerik sözcüğü gibi maskeler. Korumak için paketlenmiş sözcükleri kendi sözcüklerinizle birlikte geçirin; bkz. [FunctionWordExtractor](../concepts/features.md#functionwordextractor).

Her sözcüğü içerik sözcüğü olarak değerlendirmek için `frozenset()` geçirin (DV-MA bu durumda her sözcüğü maskeler; rakamlar, noktalama ve boşluklar yine kalır).

## İkisini birleştirme

Sapkota kategorileri + Stamatatos bozunumu temiz biçimde bir araya gelir:

```python
distorted = distort_corpus(corpus, mode="dv_ma")
extractor = CategorizedCharNgramExtractor(
    n=3, categories=("prefix", "suffix", "punct"), lowercase=True
)
fm = extractor.fit_transform(distorted)
```

Bunun neyi tuttuğuna dikkat edin. `*` maskesi `classify_ngram` için bir noktalama karakteridir; bu yüzden maskelenmiş bir sözcüğe değen her n-gram `punct` kategorisine düşer, `prefix` ve `suffix` n-gramları ise yalnızca açıkta kalan işlev sözcüklerinden gelir. DV-MA ve yukarıdaki kodla bozulmuş `"The cat was running."` üzerinde tutulan yedi özniteliğin tümü `punct` n-gramlarıdır (`***|punct`, `* w|punct`, `s *|punct`, …).

## Referans

::: bitig.forensic.char_ngrams.CategorizedCharNgramExtractor
    options:
      show_root_full_path: false

::: bitig.forensic.char_ngrams.classify_ngram

::: bitig.forensic.distortion.distort_corpus

::: bitig.forensic.distortion.distort_text
