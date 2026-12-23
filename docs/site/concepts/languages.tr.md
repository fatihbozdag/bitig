# Diller

bitig beş dil için birinci sınıf destek sunar: **İngilizce**, **Türkçe**, **Almanca**, **İspanyolca** ve **Fransızca**. Her dilin paketlenmiş işlev sözcüğü listeleri, yerel okunabilirlik formülleri ve birim testlerinden geçen dil kaynakları bulunur (Türkçenin ayrıca uçtan uca bir ayrıştırma testi vardır).

## Desteklenen diller

| Kod | Dil | Arka uç | Varsayılan model | Okunabilirlik |
|------|---------|-----------------|--------------------------|------------------------------------------|
| en | İngilizce | yerel spaCy | `en_core_web_trf` | Flesch, Flesch-Kincaid, Gunning Fog, Coleman-Liau, ARI, SMOG |
| tr | Türkçe | `spacy-stanza` | Stanza `tr` (IMST) | Ateşman, Bezirci-Yılmaz |
| de | Almanca | yerel spaCy | `de_dep_news_trf` | Flesch-Amstad, Wiener Sachtextformel |
| es | İspanyolca | yerel spaCy | `es_dep_news_trf` | Fernández-Huerta, Szigriszt-Pazos |
| fr | Fransızca | yerel spaCy | `fr_dep_news_trf` | Kandel-Moles, LIX |

## Kayıt defteri nasıl çalışır

bitig'deki her dil bağımlı nokta (ön işleme işlem hattı, işlev sözcüğü yükleme, okunabilirlik indeksi seçimi, gömme modeli varsayılanları) merkezi `LANGUAGES` kayıt defterinden okur. Bilinmeyen kodlar, desteklenen kümeyi listeleyen açıklayıcı bir hata mesajıyla anında başarısız olur.

```python
from bitig import LANGUAGES, get_language

spec = get_language("tr")
print(spec.backend)                       # 'spacy_stanza'
print(spec.default_model)                 # 'tr'
print(spec.readability_indices)           # ('atesman', 'bezirci_yilmaz')
print(spec.contextual_embedding_default)  # 'dbmdz/bert-base-turkish-cased'
```

`LanguageSpec` dondurulmuş bir veri sınıfıdır; bu nedenle özellikler iş parçacıkları ve süreçler arasında güvenle paylaşılabilir.

## Bir çalışmada dil bildirme

Bir çalışma, dilini `study.yaml` içinde yalnızca bir kez bildirir. Bu değer, kayıt defterine karşı yapılandırma yüklendiği anda doğrulanır; yazım hataları herhangi bir ayrıştırma başlamadan önce yakalanır.

```yaml
# study.yaml
preprocess:
  language: tr
```

`preprocess.spacy` (model, backend, device, exclude) kabul edilir ama henüz kullanılmaz, çünkü `bitig run` ayrıştırma yapmaz; bkz. [study.yaml şeması](../reference/config.md#preprocess).

Bir Forensic Lab vakasında dil alanı yoktur; elle ayarlamadığınız sürece vaka İngilizce olarak çalışır. Bkz. Vaka iş akışı sayfasında [Dil](../forensic/case-workflow.md#dil).

Komut satırından, `bitig init` veya `bitig ingest` komutuna `--language` bayrağını ekleyin:

```bash
bitig init mystudy --language tr
bitig ingest corpus/ --language tr --metadata corpus/metadata.tsv
```

`bitig ingest`, her zaman spaCy ile yüklenen `--spacy-model` verilmedikçe, dilin yukarıdaki tabloda yer alan varsayılan modelini ve arka ucunu yükler. Ayrıştırma yapan Python çıkarıcıları (`PosNgramExtractor`, `DependencyBigramExtractor`, `SentenceLengthExtractor`) derlem dilinin varsayılan modelini ve arka ucunu yükler. `language=` bu dilin yerine geçer, `spacy_model=` ise başka bir spaCy modelini belirtir. Tabloda bulunmayan bir dil için `spacy_model=` gerekir. Düz bir belge listesi dil bilgisi taşımaz ve `language=` verilmedikçe İngilizce olarak ayrıştırılır.

Varsayılan model kurulu değilse, kurulum komutunu belirten bir hata verilir.

Geçerli dizinde bir `study.yaml` bulunduğunda `bitig info`, yapılandırılmış dili yazdırır; böylece etkin işlem hattını tek bakışta doğrulayabilirsiniz.

## Türkçe ön koşulları

Türkçe, şu anda yerel bir spaCy işlem hattı olarak gönderilmeyen tek dildir. bitig, Türkçeyi [Stanza](https://stanfordnlp.github.io/stanza/) aracılığıyla [`spacy-stanza`](https://github.com/explosion/spacy-stanza) üzerinden yönlendirir; bu yöntem yine de yerel spaCy `Doc` nesnelerini döndürür.

```bash
uv pip install 'bitig[turkish]'
python -c "import stanza; stanza.download('tr')"
```

Stanza Türkçe modelinin indirme boyutu yaklaşık 340 MB'dir; diskte yaklaşık 700 MB yer kaplar. Bundan sonra şu yollar Stanza'yı kendiliğinden kullanır: ayrıştırmaları önbelleğe alan `bitig ingest --language tr`, Python'da ayrıştırmaları döndüren `SpacyPipeline(language="tr")` ve dili `tr` olan bir derlemde sözcük türü (POS), bağımlılık ve cümle uzunluğu çıkarıcıları.

## İşlev sözcükleri

Dil başına işlev sözcüğü listeleri `src/bitig/resources/languages/<code>/function_words.txt` konumunda yer alır. İngilizce dışındaki listeler, Universal Dependencies kapalı sınıf belirteçlerinden (ADP / CCONJ / DET / PRON / SCONJ / PART / AUX) türetilmiş, en sık görülen biçimlere indirgenmiş ve ardından elle düzenlenmiştir; neyin değiştirildiği her dosyanın başlığında yazar. Başlıca ekleme, ağaç bankalarının parçalarına ayırdığı kaynaşmış biçimlerdir: Almanca *im*, İspanyolca *del*, Fransızca *au* gibi. Türkçe listeden bu bölmenin ürettiği ekler ve ek-fiil parçaları (*di*, *dır*, *tim* gibi) çıkarılmış, *mi*, *mı* ve *mu*'nun yanına *mü* eklenmiştir. Listeler 151 (tr), 205 (de), 202 (es) ve 193 (fr) sözcük içerir. Bir listeyi yeniden oluşturmak için önce UD ağaç bankasını (treebank) indirin, sonra betiği çalıştırın. Betik dosyanın üzerine yazar; elle yapılan düzenlemeler kaybolur:

```bash
python scripts/regenerate_function_words.py --lang tr \
    --treebank path/to/UD_Turkish-BOUN \
    --out src/bitig/resources/languages/tr/function_words.txt
```

Ağaç bankası klasöründe `.conllu` dosyası ya da kapalı sınıf belirteci yoksa betik hatayla sonlanır.

İngilizce listenin (188 sözcük) kaynağı kayıtlı değildir. *upon*, *may*, *might*, *one* ve
*also* gibi yaygın işlev sözcüklerini içermez; bunların nasıl ekleneceği
[Features](features.md#functionwordextractor) sayfasında gösterilir.

## Okunabilirlik formülleri

İngilizce dışındaki her dil, `bitig.languages.readability_<code>` içinde uygulanan en az iki yerel okunabilirlik indeksiyle birlikte gelir:

- **Türkçe (tr):** Ateşman (1997), Bezirci-Yılmaz (2010)
- **Almanca (de):** Flesch-Amstad (1978), Wiener Sachtextformel (Bamberger & Vanecek, 1984)
- **İspanyolca (es):** Fernández-Huerta (1959), Szigriszt-Pazos (1993)
- **Fransızca (fr):** Kandel-Moles (1958), LIX (Björnsson, 1968)

Almanca ve Fransızca heceler, *Abend* ya da *école* gibi sözcükleri eksik sayan heceleme
noktalarına göre değil, ünlü çekirdeklerine göre sayılır (`bitig.languages._syllables`). *qu*
içindeki *u* okunmaz. Fransızcada söylenen heceler sayılır: sondaki *-e* okunmaz; *iè* ve *ié* tek
hecedir (*pièce*; *société* üç hecelidir), ancak ünsüz + *r* ya da *l* ardından iki hecedir
(*prière*, *oublié*). Şu Fransızca yazımlar bir hece hatayla sayılır: iki heceli *ie* ve *io*
(*client*, *ouvrier*, *naîtrions*), *-ent* eylem ekleri, *eu*, *ou* ya da *ie* ardından *-ille*
(*feuille*, *vieille*), *-euil*, *-ueil* ve *œil* (*fauteuil*, *accueil*), ünlüler
arasındaki *y* (*voyage*), *yeux* ve *août*.
İngilizce indeksler `textstat` kütüphanesinden gelir ve bitig'in kendiliğinden hiçbir zaman
indirmediği NLTK cmudict sözlüğünü gerektirir (`python -m nltk.downloader cmudict`).

İspanyolca heceler yazım kurallarına göre sayılır: ayrı heceye düşen yan yana ünlüler (hiatus)
ayrı sayılır (*día*, *país*, *leer* iki hecelidir), *que, qui, gue, gui* içindeki *u* okunmaz, *y*
ise ardından ünlü gelmedikçe ünlü sayılır. *h* ünlüleri her zaman ayırır; bu nedenle *prohibir* iki
yerine üç hece sayılır. Türkçede *â*, *î* ve *û* dahil her ünlü bir hecedir (*hâlâ* iki hecelidir).

Bezirci-Yılmaz, 3, 4, 5 ve 6 ya da daha çok heceli sözcüklerin **cümle başına** ortalama sayısını
kullanır. Yazarları puanı okul sınıfı olarak yorumlar: yüksek puan daha zor metin demektir;
makaledeki ortalama metnin puanı yaklaşık 9'dur.

Cümle, `.`, `!`, `?` ya da `…` işaretleri arasında kalan ve en az bir sözcük içeren bölümdür; tek
başına kalan bir kapanış tırnağı ya da sayı cümle sayılmaz. İngilizce cümleleri `textstat` sayar ve
bir ya da iki sözcüklük cümleleri de dışarıda bırakır. Puanlar, aksanlı harflerin birleşik (NFC) ya
da ayrışık (NFD) saklanmasına göre değişmez.

Bir çalışma `type: readability` bildirdiğinde, çıkarıcı `indices` bağımsız değişkeni başka
indeksler belirtmedikçe dilin varsayılan indekslerini (`LanguageSpec.readability_indices`)
kullanır. İngilizce için varsayılanlar Flesch, Flesch-Kincaid ve Gunning Fog'dur.

## Altıncı bir dil ekleme

1. `bitig.languages.registry.REGISTRY` içine bir `LanguageSpec` girişi ekleyin.
2. `src/bitig/resources/languages/<code>/function_words.txt` dosyasını oluşturun (`scripts/regenerate_function_words.py` betiğini, o dil için indirdiğiniz bir UD ağaç bankası üzerinde çalıştırın).
3. Dil için yerel okunabilirlik formülleri mevcutsa, bunları `bitig.languages.readability_<code>` içinde yazın ve `bitig.features.readability._INDEX_REGISTRY` içinde kaydedin.
4. `tests/languages/` altına birim testleri ve en az bir entegrasyon testi ekleyin.
5. `docs/site/tutorials/` altına bir öğretici sayfa ekleyin.

Tam tasarım gerekçesi için `docs/superpowers/specs/` altındaki çok dilli destek belirtimini inceleyin.
