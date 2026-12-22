# Başlarken

## Kurulum

bitig Python 3.11+ gerektirir.

=== "uv (önerilen)"

    ```bash
    uv pip install bitig "torch<2.16"
    python -m spacy download en_core_web_trf
    ```

=== "pip"

    ```bash
    pip install bitig "torch<2.16"
    python -m spacy download en_core_web_trf
    ```

### İsteğe bağlı eklentiler

```bash
uv pip install "bitig[cluster]"     # reduce/cluster için UMAP + HDBSCAN
uv pip install "bitig[bayesian]"    # hiyerarşik modeller için PyMC + arviz
uv pip install "bitig[embeddings]"  # sentence-transformers + bağlamsal BERT
uv pip install "bitig[viz]"         # plotly, kaleido
uv pip install "bitig[reports]"     # PDF rapor dışa aktarımı için weasyprint
uv pip install "bitig[gui]"         # `bitig gui` için NiceGUI + pywebview
uv pip install "bitig[turkish]"     # Türkçe için Stanza arka ucu
uv pip install "bitig[docs]"        # mkdocs + material teması (bu siteyi derlemek için)
```

spaCy modeli yalnızca `bitig ingest` ve Python API'sindeki ayrıştırmaya dayalı öznitelikler
için gereklidir; `bitig run` ham metin üzerinde çalışır. torch sınırı yalnızca `*_trf`
modelleri içindir: bu modeller, torch 2.16'da kaldırılan `torch.jit.script` işlevine
gereksinim duyan curated-transformers 0.1.x'i kullanır. Küçük model `en_core_web_sm` torch
gerektirmez; onu `bitig ingest --spacy-model` ya da Python'da `spacy_model=` ile seçin. Bunlar
verilmezse derlem dilinin varsayılan modeli yüklenir (bkz. [Diller](concepts/languages.md)).

İngilizce okunabilirlik ölçütleri CMU sesletim sözlüğünü gerektirir ve bitig bu sözlüğü hiçbir
zaman kendiliğinden indirmez. Sözlüğü bir kez `python -m nltk.downloader cmudict` ile kurun;
sözlük yoksa okunabilirlik çıkarıcısı bu komutu belirten bir hata verir.

## Beş komutla bir çalışma

```bash
bitig init my-study          # (1) bir proje dizini oluşturun
cd my-study
# (2) .txt dosyalarını corpus/ içine bırakın ve corpus/metadata.tsv ekleyin
#     (sekmeyle ayrılmış: bir filename sütunu ve author, group, year, ...)
# (3) study.yaml içinde `metadata: corpus/metadata.tsv` satırının yorumunu kaldırın
bitig info                         # (4) sürümleri ve yapılandırılmış dili denetleyin
bitig run study.yaml --name demo   # (5) bildirilen çalışmayı çalıştırın
bitig report results/demo --output results/demo/report.html
```

`bitig init`; `corpus/`, `results/`, `reports/`, `.bitig/cache/`, bir `.gitignore`, kısa bir
`README.md` ve `author` üst veri sütununa göre gruplanmış 1000 en sık sözcük üzerinde
(büyük/küçük harf ayrımı yapmadan) Burrows Delta çalıştıran bir `study.yaml` oluşturur. `metadata.tsv` oluşturmaz; Delta, `author`
sütunu içeren bir üst veri dosyası gerektirir. `bitig info`; bitig, Python, platform ve spaCy
sürümlerini ve bir proje içinde çalıştırıldığında `study.yaml` dosyasında ayarlı dili
yazdırır. `study.yaml` dosyasına başka yöntemler eklemek için
[şema başvurusuna](reference/config.md) bakın.

`bitig run`, herhangi bir yöntem başarısız olursa başarısız yöntemleri listeleyerek 1 çıkış
koduyla sonlanır (her yöntemin `error.txt` dosyası hata izini içerir). Ayrıca `--overwrite`
verilmedikçe önceki bir çalıştırmanın çıktılarını barındıran bir çalıştırma dizinine yazmayı
reddeder.

## İlk Python oturumunuz

`.txt` dosyalarından oluşan bir `corpus/` klasörü ve bir `corpus/metadata.tsv` içeren bir
dizinden çalıştırın (örneğin tartışmalı makalenin `Unknown` olarak etiketlendiği
[`examples/quickstart/`](https://github.com/fatihbozdag/bitig/tree/main/examples/quickstart)
klasörünün bir kopyası). Bu örnekte `metadata.tsv`, `corpus/` klasörünün yanında durur;
bu nedenle kopyanızda önce `cp metadata.tsv corpus/` komutunu çalıştırın.

```python
from pathlib import Path

import numpy as np

from bitig import BurrowsDelta, MFWExtractor, PCAReducer, load_corpus, plot_scatter_2d

# corpus/ altındaki her .txt dosyasını üst veri satırıyla birlikte yükleyin (filename → author, role, ...).
corpus = load_corpus(Path("corpus"), metadata=Path("corpus/metadata.tsv"))

# 1. En sık sözcük öznitelik matrisini çıkarın.
fm = MFWExtractor(n=200, scale="zscore", lowercase=True).fit_transform(corpus)

# 2. Burrows Delta'yı bilinen belgeler üzerinde eğitin ve sorgulanan belgeyi atfedin.
authors = np.array(corpus.metadata_column("author"))
known = authors != "Unknown"
delta = BurrowsDelta().fit(fm.X[known], authors[known])
questioned = [d for d, k in zip(fm.document_ids, known) if not k]
print(dict(zip(questioned, delta.predict(fm.X[~known]).tolist())))
# {'fed_50': 'Madison'}

# 3. PCA ile iki boyuta indirgeyin ve çizdirin.
pca = PCAReducer(n_components=2).fit_transform(fm)
fig = plot_scatter_2d(pca.values["coordinates"], labels=fm.document_ids, groups=list(authors))
fig.savefig("pca.png")
```

## Örnek veri: Federalist örneği

Depo ile birlikte çalıştırmaya hazır iki örnek gelir:

- [`examples/quickstart/`](https://github.com/fatihbozdag/bitig/tree/main/examples/quickstart)
  — tartışmalı 50. makale dahil 9 makale kullanan başlangıç dostu bir kılavuz.
- [`examples/federalist/`](https://github.com/fatihbozdag/bitig/tree/main/examples/federalist)
  — Mosteller & Wallace (1964) sonucunu yeniden üreten 85 makalenin tam analizi.

Sekiz eğitim makalesinin bu PCA grafiğini, hızlı başlangıç çalışmasının sonuçlarından
`examples/quickstart/render_figures.py` çizer; `bitig run` ise `pca/scatter.png` ve
`pca/pca_biplot.png` dosyalarını yazar. (50. makale `role: [train]` filtresiyle dışarıda
tutulur ve ayrıca `bitig delta ... --test-filter role=test` ile atfedilir.)

<p align="center">
  <img src="https://raw.githubusercontent.com/fatihbozdag/bitig/main/examples/quickstart/results/demo/pca/pca.png" alt="Hamilton ve Madison'ın PCA grafiği" style="max-width: 82%;">
</p>

## Sonraki adımlar

- Ortak zihinsel modeli [Kavramlar](concepts/index.md) bölümünde öğrenin.
- Doğrulama, LR çıktısı ve PAN tarzı değerlendirme için [Adli dilbilim araç takımı](forensic/index.md)na geçin.
- Mosteller & Wallace'ı [Federalist öğreticisinde](tutorials/federalist.md) yeniden üretin.
