# Yöntemler

Yöntemler, bir `FeatureMatrix`'i `Result`'a dönüştürür. Her yöntem, anlamlı olduğu yerde `sklearn` uyumludur (`fit`, `predict`, `fit_transform`).

## Yazar tespiti — Delta varyantları

Tüm Delta varyantları `_DeltaBase`'i paylaşır, z-puanlı öznitelikler üzerinde çalışır ve en yakın-merkez sınıflandırıcı üretir.

| Sınıf | Uzaklık | Referans |
|---|---|---|
| `BurrowsDelta` | ortalama mutlak L1 | Burrows 2002 |
| `ArgamonLinearDelta` | L2 (Öklid) | Argamon 2008 |
| `QuadraticDelta` | karesel L2 | — |
| `CosineDelta` | 1 − kosinüs benzerliği | Smith & Aldridge 2011 |
| `EderDelta` | frekans sırasıyla ağırlıklı L1 | Eder 2015 |
| `EderSimpleDelta` | toplam L1 (ağırlıksız) | Eder 2017 |

```python
from bitig import MFWExtractor, BurrowsDelta
fm = MFWExtractor(n=200, scale="zscore", lowercase=True).fit_transform(corpus)
y = np.array(corpus.metadata_column("author"))
clf = BurrowsDelta().fit(fm, y)
predictions = clf.predict(fm)       # en yakın-merkez etiketleri
probs = clf.predict_proba(fm)       # negatif uzaklıklar üzerinde softmax
```

### BurrowsDelta
`BurrowsDelta()`

*Şu durumda kullanın:* 2 veya daha fazla aday yazar varsa ve her birinden ~2000+ sözcüklük bilinen yazı mevcutsa; hangi yazarın sorgulandığı metni büyük olasılıkla yazdığını sıralamak istiyorsanız.
*Şu durumda kullanmayın:* yalnızca tek aday yazarınız varsa (`GeneralImpostors` doğrulamasını kullanın) ya da metinler ~500 sözcükten kısa olduğunda (sinyal gürültülü hale gelir).
*Beklenen sonuç:* aday başına bir uzaklık skoru; en düşük uzaklık tahmin edilen yazardır.

Klasik Burrows (2002) yöntemi: öznitelikleri z-puanlama, her adayın merkezine ortalama mutlak fark (L1) uzaklığı. Edebi İngilizce için iyi bir varsayılan seçim.

### CosineDelta
`CosineDelta()`

*Şu durumda kullanın:* Delta ailesine dayalı yazar tespiti için modern bir varsayılan istiyorsanız — kosinüs, belge uzunluğu farklılıklarına karşı dayanıklıdır ve L1'e kıyasla aykırı sözcüklere daha az duyarlıdır.
*Şu durumda kullanmayın:* derlem farklı türleri dikkat gözetilmeksizin harmanlıyorsa; konu, biçemi baskıladığında kosinüs daha az tanımlayıcı olur.
*Beklenen sonuç:* aday başına `[0, 2]` aralığında bir uzaklık skoru; en düşük uzaklık kazanır.

Smith & Aldridge (2011). Modern stilometride standart seçim; ayar yapmadan önce genellikle en iyi tek yöntem temelidir.

### EderDelta / EderSimpleDelta
`EderDelta()`, `EderSimpleDelta()`

*Şu durumda kullanın:* en sık sözcükler (MFW) kuyruğundaki gürültülü düşük frekanslı sözcükleri bastırmak istiyorsanız — `EderDelta` her özniteliği frekans sırasına göre ağırlıklandırır; daha az sık geçen öznitelikler daha az katkı verir.
*Şu durumda kullanmayın:* MFW listeniz zaten kısaysa (n < 100); aşağı ağırlıklandırılacak kuyruk bulunmaz.
*Beklenen sonuç:* Burrows Delta ile aynı biçim; kuyruk MFW katkıları aksi takdirde baskın olacağında farklı sıralama.

`EderDelta` (Eder 2015), n öznitelik içinde i'inci en sık olanı `(n - i) / n` ile ağırlıklandırır; sütunlar `MFWExtractor`'ın döndürdüğü gibi frekans sırasında olmalıdır. Diğer öznitelik türleri bir `UserWarning` verir. `EderSimpleDelta` ağırlıksız toplam L1 uzaklığıdır. `BurrowsDelta`'dan (ortalama L1) yalnızca sabit bir n çarpanıyla ayrılır; bu yüzden adayları Burrows ile tamamen aynı sıralar.

### ArgamonLinearDelta
`ArgamonLinearDelta()`

*Şu durumda kullanın:* L1 yerine özellikle Öklid (L2) uzaklığı istiyorsanız — z-puanlamasından sonra öznitelikler yaklaşık Gaussian dağılımlı olduğunda uygundur.
*Şu durumda kullanmayın:* MFW dağılımı aykırı değer üretecek kadar çarpıksa; L2, aykırı değerleri ikinci dereceden cezalandırır. `CosineDelta` veya `BurrowsDelta` tercih edin.
*Beklenen sonuç:* aday başına bir uzaklık skoru; diğer Delta varyantlarıyla aynı sıralama biçimi, büyük öznitelik sapmalarına farklı duyarlılık.

Argamon (2008). Gaussian üretici model altında Delta'nın olasılıksal yorumu.

### QuadraticDelta
`QuadraticDelta()`

*Şu durumda kullanın:* karesel L2 uzaklığı kullanan deneyleri yeniden üretmek istiyorsanız — karekök olmaksızın Argamon Delta'ya eşdeğerdir.
*Şu durumda kullanmayın:* aşağı akış birleştirme için kalibre edilmiş bir uzaklığa ihtiyaç duyuyorsanız; karesel uzaklıklar gerçek bir metrik değildir.
*Beklenen sonuç:* aday başına bir uzaklık skoru; Argamon Linear Delta ile monoton, dolayısıyla sıralama aynıdır.

## Karşıtlık — Zeta

Craig'in Zeta'sı (`ZetaClassic`) ve sayımları yumuşatılmış bir varyantı (`ZetaEder`), bir yazar grubunun diğerine kıyasla en çok tercih ettiği sözcük dağarcığını çıkarır.

```python
from bitig.methods.zeta import ZetaClassic
result = ZetaClassic(group_by="author", top_k=50, group_a="Hamilton", group_b="Madison").fit_transform(corpus)
df_a, df_b = result.tables   # oranlarla birlikte en yüksek k A-tercihli / B-tercihli sözcükler
```

Bir sözcüğün bir gruptaki oranı, o gruptaki **bütün belgelerin** ne kadarının sözcüğü içerdiğidir. bitig, Craig & Kinney'nin (2009) yaptığı gibi metinleri önce eşit boyutlu parçalara bölmez; bu nedenle uzun bir metin yalnızca uzun olduğu için daha çok sözcük içerir ve uzunluk üslup gibi görünebilir. Tek yazarlı bir örnek: Federalist derlemindeki 51 Hamilton makalesinin her ikincisi ilk 500 sözcüğüne kısaltıldı. Bütün makalelerin puanı 1.00'e kadar çıkar (`publius`, `found`, `had`, `could`), kısaltılmış olanlarınki 0.12'yi geçmez. Tüm makaleler 500 sözcüklük parçalara bölündüğünde ilk grubun en yüksek puanı 0.27'dir. (Kısaltılmış grubun başında o zaman 0.64 ile `york` vardır: elinde kalan her parça, New York halkına hitapla başlayan bir makale girişidir.)

Metinleriniz benzer uzunlukta değilse önce onları eşit parçalara bölün. bitig'de bunun için bir seçenek yoktur; birkaç satır Python yeterlidir:

```python
from bitig import Corpus, Document

def cut_equal(corpus, size=1000):
    pieces = []
    for doc in corpus.documents:
        words = doc.text.split()
        for n, start in enumerate(range(0, len(words) - size + 1, size), start=1):
            text = " ".join(words[start : start + size])
            pieces.append(Document(id=f"{doc.id}_{n}", text=text, metadata=dict(doc.metadata)))
    return Corpus(documents=pieces, language=corpus.language)

result = ZetaClassic(group_by="author", group_a="Hamilton", group_b="Madison").fit_transform(
    cut_equal(corpus)
)
```

Metnin sonunda artan sözcükler atılır, `size` değerinden kısa bir metin ise tümüyle dışarıda kalır; bu nedenle en kısa metninizin ulaştığı bir `size` seçin. Oranlar bu durumda parçaların payıdır ve uzun bir metin kısa bir metinden daha çok parçayla sayılır. `bitig zeta`, `bitig run` ya da bir vaka için parçaları dosya olarak kaydedip onları kullanın:

```python
from pathlib import Path

out = Path("corpus_cut")
out.mkdir()
rows = ["filename\tauthor"]
for doc in cut_equal(corpus).documents:
    (out / f"{doc.id}.txt").write_text(doc.text, encoding="utf-8")
    rows.append(f"{doc.id}.txt\t{doc.metadata['author']}")
(out / "metadata.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
```

`group_a` ve `group_b` ya birlikte verilir ya da hiç verilmez (varsayılan: en çok belgesi olan iki grup). Bilinmeyen ya da aynı olan gruplar `ValueError` verir. Eşit puanlı sözcükler alfabetik sıralanır; `top_k` sınırına hangilerinin gireceğini de bu sıra belirler.

### ZetaClassic
`ZetaClassic(group_by=..., top_k=..., group_a=..., group_b=...)`

*Şu durumda kullanın:* iki önceden tanımlanmış yazar grubunuz (veya yazarınız) varsa ve her grubun diğerine kıyasla hangi sözcükleri tercih ettiğini öğrenmek istiyorsanız — Craig'in klasik Zeta'sı.
*Şu durumda kullanmayın:* yalnızca bilinmeyen bir belgeyi adaylara karşı sıralamak istiyorsanız (bunun yerine Delta kullanın) ya da gruplarınız çok küçükse (her grupta <10 belge).
*Beklenen sonuç:* en yüksek k sözcüklük iki tablo; her sözcüğün A'daki ve B'deki oranı; büyük farklar belirleyici sözcük dağarcığıdır.

### ZetaEder
`ZetaEder(group_by=..., top_k=..., group_a=..., group_b=...)`

*Şu durumda kullanın:* iki grubunuzun boyutu farklıysa ve oranların yumuşatılmasını istiyorsanız: her oran `(sayım + 0.5) / (n + 1)` olur; bu, oranı 0.5'e doğru, küçük grupta daha güçlü biçimde çeker.
*Şu durumda kullanmayın:* Burrows/Craig dönemi sonuçlarını karşılaştırma amacıyla yeniden üretiyorsanız; tarihsel eşlik için `ZetaClassic` kullanın.
*Beklenen sonuç:* `ZetaClassic` ile aynı çıktı biçimi. İki grup da n belge içeriyorsa her puan klasik puanın n / (n + 1) katıdır; dolayısıyla sıralama, eşit puanlı sözcüklerin kendi arasındaki sırası dışında aynıdır.

Adına karşın bu, R'ın stylo paketindeki `zeta.eder` değildir; o işlev (p_A − p_B) / (p_A + p_B) hesaplar ve +1 ya da −1 puan alan sözcükleri atar. İki sözcük listesi karşılaştırılamaz.

## Boyut indirgeme

Tüm indirgeyiciler bir `FeatureMatrix` kabul eder ve 2 boyutlu / n boyutlu koordinatları `values["coordinates"]` içinde barındıran bir `Result` döndürür. Anahtar sözcük argümanları alttaki scikit-learn (veya `umap-learn`) kestiricisine olduğu gibi geçirilir; aşağıdaki parametreler onlarındır.

### PCAReducer
`PCAReducer(n_components=2)`

*Şu durumda kullanın:* eksenlerin dik varyans yönleri olduğu hızlı, yorumlanabilir bir 2 veya 3 boyutlu projeksiyon istiyorsanız. "Derlemimi görselleştir" soruları için varsayılan seçim.
*Şu durumda kullanmayın:* yazar farklılıkları son derece doğrusal değilse; PCA'nın doğrusal eksenleri kavisli manifoldları kaçırır.
*Beklenen sonuç:* `coordinates` (n_docs × n_components) + bileşen başına `explained_variance_ratio` + `loadings` (n_components × n_features).

### UMAPReducer
`UMAPReducer(n_components=2, n_neighbors=15, min_dist=0.1)`

*Şu durumda kullanın:* hem yerel *hem de* küresel yapıyı koruyan doğrusal olmayan bir projeksiyon istiyorsanız — genellikle stilometrik özniteliklerin en iyi görünen 2 boyutlu görselleştirmesi.
*Şu durumda kullanmayın:* bir tohum sabitlemeden yeniden üretilebilirliğe ihtiyaç duyuyorsanız — UMAP stokastiktir. Her zaman `random_state` ayarlayın.
*Beklenen sonuç:* `coordinates` (n_docs × n_components). `bitig[cluster]` gerektirir.

### TSNEReducer
`TSNEReducer(n_components=2, perplexity=30)`

*Şu durumda kullanın:* yerel komşuluk yapısını vurgulayan doğrusal olmayan bir projeksiyon istiyorsanız — yazarlar sıkı kümelenir.
*Şu durumda kullanmayın:* kümeler arası uzaklıkların anlamlı olması gerekiyorsa (t-SNE bunları bozar) ya da koordinatları aşağı akış yöntemi için öznitelik olarak kullanmayı planlıyorsanız.
*Beklenen sonuç:* `coordinates` (n_docs × n_components). `random_state` olmadan belirleyici değildir. `perplexity` belge sayısından küçük olmalıdır.

### MDSReducer
`MDSReducer(n_components=2)`

*Şu durumda kullanın:* öznitelik vektörleri arasındaki çiftler arası (Öklid) uzaklıkları olabildiğince gerçeğe yakın korumaya çalışan bir projeksiyon istiyorsanız — dendrogram + dağılım grafiğini birlikte yorumlamak için uygundur.
*Şu durumda kullanmayın:* büyük bir derlem (>500 belge) varsa; MDS kötü ölçeklenir.
*Beklenen sonuç:* `coordinates` (n_docs × n_components) + `stress` (düşükse daha iyi uyum). Varsayılan metrik MDS'dir; scikit-learn ≥ 1.8 ile metrik olmayan MDS için `metric_mds=False` verin (eski mantıksal `metric=True/False` 1.8'den beri kullanımdan kaldırılmıştır ve 1.10 tarafından reddedilir).

## Kümeleme

Kümeleyiciler bir `FeatureMatrix` kabul eder ve küme etiketleri üretir; hiyerarşik kümeleme ayrıca dendrogramlar için bağlantı matrisini döndürür.

### HierarchicalCluster
`HierarchicalCluster(n_clusters=2, linkage="ward", metric="euclidean")`

*Şu durumda kullanın:* yaprakların belgeler, dal yüksekliklerinin uzaklıklar olduğu bir dendrogram — stilometrinin kanonik görselleştirmesi — istiyorsanız.
*Şu durumda kullanmayın:* derlem dendrogram incelemesinin artık pratik olmayacağı kadar büyükse (>2000 belge).
*Beklenen sonuç:* `n_clusters`'ta kesilmiş `labels` (n_docs,) + `scipy.cluster.hierarchy.dendrogram` ile kullanılabilir `linkage` (scipy bağlantı matrisi). `"ward"` her zaman Öklid uzaklığı kullandığından onda `metric` yok sayılır.

Desteklenen bağlantılar: `"ward"` (varsayılan, varyansı en aza indiren), `"average"`, `"complete"`, `"single"`.

### KMeansCluster
`KMeansCluster(n_clusters=3, random_state=42)`

*Şu durumda kullanın:* tahmini bir küme sayınız varsa ve benzer boyutlu küresel kümeler istiyorsanız — en hızlı kümeleme seçeneği.
*Şu durumda kullanmayın:* küme boyutları çok eşitsizse, küme şekilleri uzunsa veya `n_clusters`'ı önceden bilmiyorsanız (`HDBSCANCluster` kullanın).
*Beklenen sonuç:* `labels` (n_docs,) + `centers` (küme merkezleri) + `inertia`. Yeniden üretilebilir etiketler için `random_state` ayarlayın (varsayılan `None`).

### HDBSCANCluster
`HDBSCANCluster(min_cluster_size=5)`

*Şu durumda kullanın:* küme sayısını önceden bilmiyorsanız, değişken küme yoğunluğu bekliyorsanız veya "gürültü" noktalarının aykırı değer (-1) olarak etiketlenmesini istiyorsanız.
*Şu durumda kullanmayın:* derlem küçükse (<30 belge); HDBSCAN'ın yoğunluk tahminleri kararsız hale gelir.
*Beklenen sonuç:* gürültü için -1 içeren `labels` (n_docs,); `probabilities` (küme üyelik güveni). `bitig[cluster]` gerektirir.

## Konsensüs ağaçları

### BootstrapConsensus
`BootstrapConsensus(mfw_bands=[100, 200, 300], replicates=100)` (`mfw_bands` zorunludur; `replicates` varsayılanı 100'dür). Bir `Corpus` alır ve kendi MFW özniteliklerini uydurur.

*Şu durumda kullanın:* dendrogram için sağlamlık kanıtı istiyorsanız — dendrogramı farklı MFW sayıları ve farklı belge alt kümeleriyle yeniden kurun ve hangi kladların hayatta kaldığını görün.
*Şu durumda kullanmayın:* hızlı tek bir görselleştirmeye ihtiyaç duyuyorsanız; bootstrap birçok öznitelik çıkarma + kümeleme döngüsü çalıştırır.
*Beklenen sonuç:* klade destek değerleriyle Newick formatında konsensüs ağacı. Her tekrar belgeleri de alt örnekler (`subsample`, varsayılan 0.8); bu nedenle bir kladın desteği, **tüm üyelerini içeren** ağaçlar arasında o kladın klade olarak göründüğü ağaçların oranıdır. Her ağaç, z-puanlı MFW ve Öklid uzaklıkları üzerinde Ward bağlantısı kullanır. Boşluk, virgül, ayraç ya da benzeri karakterler içeren belge adları Newick dizgisinde tırnak içine alınır.

Konsensüs ağacı, desteği `support_threshold` değerinden (varsayılan 0.5) kesinlikle büyük olan ve ağaçların en az onda birinde (ve en az iki ağaçta) görünebilecek durumda olan kladlardan kurulur. Kladlar azalan destek sırasıyla alınır; daha önce alınmış bir kladla çelişen klad atlanır. Böylece her belge ağaçta tam bir kez yer alır; hiçbir kladın çözümlemediği belgeler ortak bir politomide kalır. `values["consensus_clades"]`, kabul edilen kladları üyeleri, destekleri ve uygun ağaç sayılarıyla (`eligible_trees`) listeler; `values["support"]` ise dışarıda kalanlar dahil, görülen her kladın desteğini içerir.

Belgeler alt örneklendiğinde büyük bir klad az sayıda alt örnekleme sığar; bu nedenle ağaç çoğunlukla küçük grupları gösterir: yazarı bilinen 71 Federalist makalesinde en çok 3–5 makale (100–500 arası bantlar, 20 tekrar, dört tohum). `subsample=1.0` ile yalnızca MFW bantları değişir ve bir bant içindeki tekrarlar aynıdır. `subsample` yaklaşık 0.35'in altındaysa belge çiftleri bile yeterli sayıda ağaçta birlikte bulunmaz; hiçbir klad en az ağaç koşulunu karşılamazsa ağaç çözümlenmemiş kalır ve bitig uyarı verir.

Eder (2017) MFW bantları üzerinde önyükleme yapar; bitig ayrıca belgeleri de alt örnekler, Eder'in yöntemi bunu yapmaz.

## Sınıflandırma + çapraz doğrulama

Herhangi bir sklearn sınıflandırıcı (`"logreg"`, `"svm_linear"`, `"svm_rbf"`, `"rf"`, `"hgbm"`) `build_classifier(name, **kwargs)` ile, ayrıca `cross_validate_bitig(clf, None, y, extractor=..., corpus=..., cv_kind=..., groups_from=...)`; bu işlev öznitelik çıkarıcıyı her eğitim katında yeniden uydurur, böylece dışarıda tutulan belgeler sözcük dağarcığını ya da z-puanlarını etkilemez. (Bunun yerine önceden hesaplanmış bir `fm` geçirmeye izin verilir; ancak `fm` tüm belgeler üzerinde uydurulduysa test belgeleri özniteliklere sızar.)

*Şu durumda kullanın:* etiketli belgeleriniz (yazar veya grup) varsa ve standart makine öğrenmesi performans ölçütleri — doğruluk, sınıf başına kesinlik / duyarlılık / F1 — istiyorsanız.
*Şu durumda kullanmayın:* sınıf başına ~20'den az belgeniz varsa; çapraz doğrulama istatistiksel olarak anlamsız hale gelir. Ayrıca tek vaka doğrulaması için kullanmayın (`GeneralImpostors` kullanın).
*Beklenen sonuç:* `accuracy`, kat dışı `predictions`, sınıf başına bir `classification_report` sözlüğü (`per_class`) ve sınıflandırıcının `predict_proba`'sı varsa `proba` / `classes` içeren bir sözlük.

Üç çapraz doğrulama stratejisi (`cv_kind`):

- `stratified` (varsayılan) — `folds` bölmeli (varsayılan 5) StratifiedKFold; `seed` karıştırmayı denetler. Aynı yazarın belgeleri hem eğitim hem test katlarında yer alabilir; yazar tespiti için gereken de budur.
- `loao` — `groups_from` üzerinde LeaveOneGroupOut. Hedef yazar **değilse** (ör. dönem, tür, Ana dil grubu) bunu *bir-yazar-dışarıda* olarak kullanın: belge başına yazarı `groups_from` olarak verin; böylece her test belgesi modelin hiç görmediği bir yazardan gelir ve puan yazar kimliğine dayanamaz. Yazar tespitinde (hedef = yazar) bir-yazar-dışarıda, eğitimde bulunmayan bir sınıfı dışarıda tutar; `y`'nin her sınıfı yalnızca bir grupta geçiyorsa (yeniden etiketleme ya da yazarlar için uyruk gibi bir kabalaştırma) `ValueError` verir.
- `leave_one_text_out` — LeaveOneOut

`"hgbm"`, bölme yapabilmek için her eğitim katında en az 2 × `min_samples_leaf` (varsayılan olarak 40) belge gerektirir ve daha küçük katlarda uyarı verir.

## Bayesian

### BayesianAuthorshipAttributor
`BayesianAuthorshipAttributor()`

*Şu durumda kullanın:* N aday yazar üzerinde ilkeli Dirichlet düzleştirmesiyle posteriyor olasılıkları istiyorsanız — Wallace–Mosteller Federalist yaklaşımı.
*Şu durumda kullanmayın:* öznitelikleriniz ölçeklenmişse. Ham sayımlar bekler (`MFWExtractor(scale="none")`): z-puanları reddedilir, `"l1"` frekansları ise o kadar küçüktür ki önsel dağılım baskın gelir.
*Beklenen sonuç:* `predict_proba`, belge başına adaylar üzerinde posteriyor olasılık vektörleri döndürür. `bitig[bayesian]` gerekmez — bu varyant saf NumPy'dır.

### HierarchicalGroupComparison
`HierarchicalGroupComparison(group_by=..., chains=2, samples=500, tune=500, seed=42)`, ardından `.fit_transform(fm, y, groups)`

*Şu durumda kullanın:* iki yazar popülasyonunun stilistik bir öznitelik açısından sistematik biçimde farklılaşıp farklılaşmadığını tam yazar başına belirsizlikle sınamak istiyorsanız — PyMC değişken-kesişim modeli.
*Şu durumda kullanmayın:* grup başına yalnızca bir yazarınız varsa (havuzlama sinyali yok) ya da hızlı bir tarama yöntemine ihtiyaç duyuyorsanız (MCMC örneklemesi yavaştır; önce frekansçı Zeta kullanın).
*Beklenen sonuç:* `fit_transform(fm, y, groups)` belge başına yazar etiketlerini `y` ve grup etiketlerini `groups` alır ve `fm`'nin her sütunu için bir model uydurur (iki veya daha fazla grup olabilir). Öznitelik başına bir girdi içeren `{"results": [...]}` sözlüğünü döndürür: standartlaştırılmış öznitelik ölçeğinde grup ortalamalarının (`mu_group`) ve standart sapmalarının (`sigma_group`) arviz özeti ile geri dönüştürmek için ortalama ve standart sapma. `divergences`, ıraksayan geçişlerin sayısıdır; varsa bir `UserWarning` verilir. NaN ya da sonsuz değerler `ValueError` verir. `bitig[bayesian]` gerektirir.

## Adli dilbilim yöntemleri

`bitig.forensic` altında:

*Şu durumda kullanın:* bitig'in tek vaka doğrulamasını veya kalibrasyon katmanını kullanmak istiyorsanız — yöntem başına ayrıntılı açıklamalar için özel [Adli dilbilim araç takımı](../forensic/index.md) sayfalarına bakın.
*Şu durumda kullanmayın:* kapalı bir aday kümeniz varsa ve yalnızca yazar tespiti istiyorsanız — yukarıdaki Delta varyantlarını kullanın.
*Beklenen sonuç:* [0, 1] aralığında puanlar (olabilirlik oranı değil; `GeneralImpostors` için yüksek, `Unmasking` için düşük değer aynı yazar yönündedir) ve dışarıda tutulan denemeler üzerinde uydurulmuş `CalibratedScorer` aracılığıyla kalibre edilmiş posterior'lar ile deneme başına log-OO'lar.

| Yöntem | Görev | Referans |
|---|---|---|
| `GeneralImpostors` | tek sınıflı yazar doğrulama | Koppel & Winter 2014 |
| `Unmasking` | iki uzun metnin karşılaştırılması (öznitelikler kaldırılırken ortalama doğruluk; düşük = aynı yazara daha çok benzer) | Koppel & Schler 2004; Koppel, Schler & Bonchek-Dokow 2007 |
| `CalibratedScorer` | herhangi bir puanlayıcının Platt / izotonik kalibrasyonu | Platt 1999; Niculescu-Mizil & Caruana 2005 |

Bkz. [Adli dilbilim araç takımı](../forensic/index.md).

## Sonraki adım

- [Sonuçlar ve köken bilgisi](results.md) — her yöntemin döndürdüğü değer.
