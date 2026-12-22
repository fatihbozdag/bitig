# Öğretici: PAN-CLEF yazar doğrulama

PAN-CLEF tarzı bir yapı üzerinde uçtan uca adli yazar doğrulama işlem hattı. Sonunda şunlara
sahip olacaksınız: **kalibre edilmiş bir General Impostors puanlayıcı**, tam **PAN metrik seti**,
bir **Tippett grafiği** ve LR çerçeveli ve delil zinciri meta verisi içeren bir
**adli HTML raporu**.

!!! info "PAN-CLEF hakkında"
    [PAN @ CLEF](https://pan.webis.de) paylaşımlı görevi, 2013–2015 ve 2020–2023 yıllarında
    yazar doğrulama görevleri düzenledi. Bir derlem *denemelerden* oluşur; her deneme bilinen
    ve sorgulanan metni karşılaştırır ve `same-author` ya da `different-author` olarak
    etiketlenir. PAN 2022, AUC, F1, c@1, F0.5u ve Brier ile değerlendirme yaptı. bitig'in
    `PANReport` sınıfında AUC, c@1, F0.5u ve Brier vardır; ayrıca ECE ve C_llr eklenir.

    Bu öğretici, gerçek PAN derlemi indirmesi gerektirmeden uçtan uca çalışması için
    **yapay** bir PAN tarzı veri kümesi kullanır. Gerçek veriler için 1. ve 2. adımların
    yerine [Gerçek PAN verilerine geçiş](#gercek-pan-verilerine-gecis) bölümündeki
    `load_pan_trials` işlevini kullanın.

## Görev

Girdi:

- Çok sayıda yazarın belgelerinden oluşan bir **referans popülasyon** (*sahte yazar havuzu*).
- Her biri şunları içeren bir **doğrulama denemeleri kümesi**:
    - `questioned_id` — tek bir sorgulanan belge
    - `known_ids` — bir veya daha fazla bilinen-yazarlı belge
    - `is_target` — ikili gerçek etiket (1 = Q ve K'yı aynı yazar yazdı; 0 = farklı)

Her deneme için üretin:

- **Kalibre edilmiş posterior** p(aynı-yazar | kanıt)
- **log₁₀ olabilirlik oranı**
- AUC, c@1, F0.5u, Brier, ECE, C_llr içeren genel **PANReport**

## 1. Yapay derlem oluşturun

```python
import numpy as np
from bitig.corpus import Corpus, Document

rng = np.random.default_rng(42)
VOCAB = [
    # Letter-only tokens so MFW's regex picks them up
    *[f"{a}{b}" for a in "abcdefgh" for b in "abcdefgh"]
]

def _author_profile():
    """Each author has an idiosyncratic Dirichlet profile over the shared vocabulary."""
    return rng.dirichlet(np.ones(len(VOCAB)) * 0.4)

def _sample_doc(profile, n_words=800):
    return " ".join(rng.choice(VOCAB, size=n_words, p=profile).tolist())

N_AUTHORS = 40
authors = {f"A{i:02d}": _author_profile() for i in range(N_AUTHORS)}

# Two docs per author: one goes to the known set, one is the candidate for questioning.
documents = []
for author, profile in authors.items():
    for sample_idx in range(2):
        doc_id = f"{author}_s{sample_idx}"
        documents.append(
            Document(
                id=doc_id,
                text=_sample_doc(profile),
                metadata={"author": author, "sample": sample_idx},
            )
        )
corpus = Corpus(documents=documents)
print(f"Corpus: {len(corpus)} documents from {N_AUTHORS} authors")
```

## 2. Denemeleri tanımlayın

PAN denemesinin bilinen K kümesi, sorgulanan Q belgesi ve bir etiketi vardır. Aynı-yazar
ve farklı-yazar çiftleri arasında dengeli olan denemeler oluştururuz.

```python
from dataclasses import dataclass

@dataclass
class Trial:
    trial_id: str
    known_ids: list[str]
    questioned_id: str
    is_target: int          # 1 = same author; 0 = different

trials: list[Trial] = []
author_list = sorted({d.metadata["author"] for d in documents})

for candidate in author_list:
    # Known set: the candidate's sample 0.
    k_id = f"{candidate}_s0"

    # Same-author trial: questioned = the candidate's sample 1.
    trials.append(Trial(
        trial_id=f"T_{candidate}_same",
        known_ids=[k_id],
        questioned_id=f"{candidate}_s1",
        is_target=1,
    ))

    # Different-author trial: questioned = sample 1 from a random OTHER author.
    other = rng.choice([a for a in author_list if a != candidate])
    trials.append(Trial(
        trial_id=f"T_{candidate}_diff_{other}",
        known_ids=[k_id],
        questioned_id=f"{other}_s1",
        is_target=0,
    ))

print(f"{len(trials)} trials ({sum(t.is_target for t in trials)} target / "
      f"{sum(1 - t.is_target for t in trials)} non-target)")
```

## 3. Paylaşımlı bir öznitelik uzayı çıkarın

Q, K ve sahte yazarların aynı sözcük dağarcığında bulunması için öznitelik matrisini bir kez
birleştirilmiş derlem üzerinde oluşturun.

```python
from bitig import MFWExtractor

fm = MFWExtractor(n=500, scale="zscore", lowercase=True).fit_transform(corpus)

# Index by document id for easy slicing below.
id_to_row = {doc_id: i for i, doc_id in enumerate(fm.document_ids)}
```

## 4. Her deneme için General Impostors çalıştırın

Her deneme için şunları bir araya getiririz:

- Sorgulanan belge satırı
- Bilinen belge satırları
- Sahte yazar havuzu = aday yazar hariç herkes

```python
from bitig.features import FeatureMatrix
from bitig.forensic import GeneralImpostors

def slice_fm(rows: list[int]) -> FeatureMatrix:
    return FeatureMatrix(
        X=fm.X[rows],
        document_ids=[fm.document_ids[i] for i in rows],
        feature_names=fm.feature_names,
        feature_type=fm.feature_type,
    )

gi = GeneralImpostors(n_iterations=100, feature_subsample_rate=0.5, seed=42)

scores, labels = [], []
for trial in trials:
    q_rows = [id_to_row[trial.questioned_id]]
    k_rows = [id_to_row[kid] for kid in trial.known_ids]
    candidate_author = corpus.documents[k_rows[0]].metadata["author"]

    # Impostor pool: all docs from OTHER authors except the questioned one itself.
    impostor_rows = [
        id_to_row[d.id]
        for d in corpus.documents
        if d.metadata["author"] != candidate_author and d.id != trial.questioned_id
    ]

    result = gi.verify(
        questioned=slice_fm(q_rows),
        known=slice_fm(k_rows),
        impostors=slice_fm(impostor_rows),
    )
    scores.append(result.values["score"])
    labels.append(trial.is_target)

scores = np.array(scores)
labels = np.array(labels)
print(f"mean score (target trials): {scores[labels == 1].mean():.3f}")
print(f"mean score (non-target):    {scores[labels == 0].mean():.3f}")
```

Bu yapay kurulumdaki çıktı (bitig'in geliştirme sürümü, numpy 2.5.3 ve scikit-learn 1.10.0 ile):

```
Corpus: 80 documents from 40 authors
80 trials (40 target / 40 non-target)
mean score (target trials): 1.000
mean score (non-target):    0.101
```

Aynı-yazar denemelerinin hepsi 100 yinelemenin tümünü kazanır; yapay yazarları ayırt etmek
gerçek PAN verisine göre çok daha kolaydır.

Buradaki her denemede tek bir bilinen belge vardır. Birden çok bilinen belge varsa
`GeneralImpostors` her yinelemede sorgulanan metni bunlardan rastgele çekilen biriyle
karşılaştırır. Puanlar bu durumda uç değerlerden uzaklaşır; kalibrasyonu, vakadakiyle aynı
sayıda bilinen belge içeren denemelerle yapın. Bkz.
[Doğrulama](../forensic/verification.md#general-impostors).

## 5. Kalibre edin

Ham GI puanları ayrım biçimlidir ancak olasılık değildir. Çıktının savunulabilir bir posterior
olması için ayrılmış bir bölümde kalibre edin.

```python
from bitig.forensic import CalibratedScorer, log_lr_from_probs

# 60/40 split — calibrate on the first 60%, evaluate on the rest.
n = len(scores)
cut = int(0.6 * n)
perm = rng.permutation(n)
cal_idx, test_idx = perm[:cut], perm[cut:]

scorer = CalibratedScorer(method="platt").fit(scores[cal_idx], labels[cal_idx])
test_probs = scorer.predict_proba(scores[test_idx])
test_log_lrs = scorer.predict_log_lr(scores[test_idx])
test_labels = labels[test_idx]

print(f"calibrated posterior range: [{test_probs.min():.2f}, {test_probs.max():.2f}]")
print(f"log-LR range:               [{test_log_lrs.min():.2f}, {test_log_lrs.max():.2f}]")
```

```
UserWarning: 3 log-LR value(s) reached the calibration-size cap (|log10 LR| <= 1.68); the calibration set cannot support stronger evidence
calibrated posterior range: [0.02, 0.95]
log-LR range:               [-1.68, 1.35]
```

`predict_log_lr` kalibrasyon kümesinin önsel oranını (burada 21 hedef / 27 hedef-dışı
deneme) böler; bu yüzden log-LR, posterior'un logit'i ile aynı değildir. Her değer **tek bir
denemenin** LR'sidir: buradaki her aynı-yazar test denemesi log₁₀ LR = +1,35 (LR ≈ 22)
alır, farklı-yazar denemeleri −1,68 ile +0,19 arasında kalır (LR ≈ 0,02 ile 1,6).

Kalibrasyon kümesinde puanlar iki sınıfı kusursuz ayırır; bu yüzden kanıtın ne kadar güçlü
olabileceğini kalibrasyon denemelerinin sayısı sınırlar. Platt'ın yumuşatılmış hedefleri
uydurulan eğriyi sonlu tutar ve `|log₁₀ LR|`, `log₁₀(n)` ile, burada `log₁₀(48)` = 1,68
ile sınırlanır. Uyarı, üç farklı-yazar denemesinin bu sınıra ulaştığını bildirir. Bkz.
[Kalibrasyon](../forensic/calibration.md#platt-kalibrasyonu).

## 6. PAN değerlendirmesi

```python
from bitig.forensic import compute_pan_report

report = compute_pan_report(
    probs=test_probs,
    y=test_labels,
    log_lrs=test_log_lrs,
    c_at_1_margin=0.05,   # 5 % abstention band around 0.5
)
for k, v in report.to_dict().items():
    if isinstance(v, float):
        print(f"  {k:12s} {v:.3f}")
    else:
        print(f"  {k:12s} {v}")
```

Yapay kurulumdaki çıktı:

```
  auc          1.000
  c_at_1       0.999
  f05u         0.960
  brier        0.013
  ece          0.068
  cllr_bits    0.128
  n_target     19
  n_nontarget  13
```

Rastgele 60/40 bölme 32 test denemesi bırakır (19 aynı-yazar, 13 farklı-yazar). Bir
farklı-yazar denemesi p = 0,549 ile 0,05'lik bandın içinde kalır, yani yanıtsız sayılır.
PAN değerlendiricisi yalnızca tam p = 0,5'i yanıtsız sayar; varsayılan budur
(`c_at_1_margin=0.0`, `f05u_margin=0.0`) ve yayımlanmış PAN puanlarıyla yalnızca
varsayılan karşılaştırılabilir. AUC kusursuzdur. ECE (0,07) ve C_llr (0,13 bit) düşüktür
ama 0 değildir: aynı-yazar denemeleri 1 yerine p = 0,95 alır ve bir farklı-yazar
denemesinin LR'si 1'in biraz üzerindedir.

## 7. Tippett grafiği

```python
import matplotlib.pyplot as plt
from bitig.forensic import tippett

data = tippett(test_log_lrs, test_labels)

fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
ax.step(data["thresholds"], data["target_cdf"],
        where="post", label="same author", linewidth=2)
ax.step(data["thresholds"], data["nontarget_cdf"],
        where="post", label="different author", linewidth=2, linestyle="--")
ax.set_xlabel(r"log$_{10}$(LR) threshold")
ax.set_ylabel(r"P(log$_{10}$-LR ≥ threshold | class)")
ax.set_title("Tippett plot — GI + Platt calibration")
ax.legend()
fig.tight_layout()
fig.savefig("tippett.png", dpi=300, bbox_inches="tight")
```

İyi ayrım yapan bir sistem, pozitif log-LR'ler boyunca hedef CDF'nin 1,0'a yakın kalmasını
ve hedef-dışı CDF'nin hızla düşmesini gösterir.

## 8. Adli HTML raporu

Vaka olarak bir test denemesi seçin, sonucunu bitig `Result` olarak kaydedin, `Provenance`
üzerine delil zinciri meta verisi damgalayın ve LR çerçeveli adli raporu oluşturun.

```python
import json
import spacy
from pathlib import Path
from bitig.provenance import Provenance
from bitig.result import Result
from bitig.report import build_forensic_report

run_dir = Path("pan_demo")
(run_dir / "gi").mkdir(parents=True, exist_ok=True)

# An LR is a statement about ONE trial (one Q against one K), never an average
# over a mixed set of same- and different-author trials. Report one case here.
test_ids = [trials[i].trial_id for i in test_idx]
case = 0
case_log_lr = float(test_log_lrs[case])
print(f"case {test_ids[case]}: log10 LR = {case_log_lr:+.2f}, LR = {10 ** case_log_lr:.2f}")

result = Result(
    method_name="general_impostors",
    params={"n_iterations": 100, "feature_subsample_rate": 0.5, "seed": 42},
    values={
        "trial_id": test_ids[case],
        "gi_score": float(scores[test_idx][case]),
        "calibrated_posterior": float(test_probs[case]),
        "log10_lr": case_log_lr,
    },
    provenance=Provenance.current(
        spacy_model="n/a",
        spacy_version=spacy.__version__,
        corpus_hash=corpus.hash(),
        feature_hash=fm.provenance_hash,
        seed=42,
        resolved_config={"method": "pan_tutorial"},
        questioned_description=f"questioned document of trial {test_ids[case]} (synthetic corpus)",
        known_description="one known sample of the candidate author",
        hypothesis_pair="H1: candidate wrote Q; H0: different author wrote Q",
        acquisition_notes="synthetic Dirichlet-multinomial profiles, seed 42",
        custody_notes="reproducible from tutorial code above",
    ),
)
result.save(run_dir / "gi")

build_forensic_report(
    run_dir,
    output=run_dir / "report.html",
    title="PAN-style verification — demo",
    lr_summaries={"general_impostors": {
        "log_lr": f"{case_log_lr:.2f}",
        "lr":     f"{10 ** case_log_lr:.2f}",
    }},
)
print(f"report: {run_dir / 'report.html'}")
```

```
case T_A30_same: log10 LR = +1.35, LR = 22.32
report: pan_demo/report.html
```

Rapora test kümesinin ortalama log-LR'sini koymayın: test kümesi aynı- ve farklı-yazar
denemelerini karıştırır ve bunların ortalaması hiçbir vakanın LR'si değildir. Size sorulan
denemenin LR'sini raporlayın; sistemi çok sayıda deneme üzerinden betimlemek için PAN
ölçütlerini ve Tippett grafiğini kullanın.

HTML'yi tarayıcıda açın: hipotez bloğu, delil zinciri bloğu, ENFSI sözel ölçeği yorumuyla
raporlanan denemenin LR'si, kaydedilen değerler ve parametreler ile yeniden üretilebilirlik köken bilgisini içeren tek sayfalık adli
bir rapor elde edersiniz.

## Gerçek PAN verilerine geçiş

PAN 2022 eğitim verisi iki dosyadan oluşur: her satırında `id`, `discourse_type` ve `pair`
(iki metin) bulunan `pairs.jsonl` ile `id`, `same` ve `authors` bulunan `truth.jsonl`. Bu
yükleyici, çiftin ilk metnini bilinen, ikincisini sorgulanan metin olarak alır:

```python
import json

def load_pan_trials(pairs_path, truth_path):
    """Read PAN 2022 pairs.jsonl and truth.jsonl; return (corpus, trials)."""
    with open(truth_path, encoding="utf-8") as f:
        truth = {obj["id"]: obj for obj in map(json.loads, f)}
    documents, trials = [], []
    with open(pairs_path, encoding="utf-8") as f:
        for obj in map(json.loads, f):
            pair_id, label = obj["id"], truth[obj["id"]]
            for side, text, author in zip("kq", obj["pair"], label["authors"]):
                documents.append(
                    Document(id=f"{pair_id}_{side}", text=text, metadata={"author": author})
                )
            trials.append(Trial(
                trial_id=pair_id,
                known_ids=[f"{pair_id}_k"],
                questioned_id=f"{pair_id}_q",
                is_target=int(label["same"]),
            ))
    return Corpus(documents=documents), trials
```

`corpus, trials = load_pan_trials("pairs.jsonl", "truth.jsonl")` ile 3. ve 4. adımlar olduğu
gibi çalışır. Sahte yazar havuzu bu durumda aynı dosyadaki, başka yazarlara ait tüm
metinlerdir. Yazar etiketleriniz yoksa başka yazarların metinlerinden kendi havuzunuzu
sağlayın. Aynı metin birden çok çiftte geçebilir; sorgulanan metinle aynı olan sahte yazar
metinlerini çıkarın, çünkü `GeneralImpostors` bunlar için yalnızca uyarı verir.

İndirme talimatları ve derlem lisans koşulları
[pan.webis.de](https://pan.webis.de) adresindedir. PAN 2020 ve 2022 yazar doğrulama
derlemleri en büyük kamuya açık aynı-yazar kıyaslama veri kümeleri arasındadır.

## Yeniden üretilebilirlik notları

- Bu öğreticideki her rastgele seçim tohumlanmıştır (`rng = np.random.default_rng(42)` +
  `GeneralImpostors(seed=42)` + deterministik olan `scorer.method="platt"`).
- Aynı Python + numpy + scikit-learn sürümleriyle yeniden çalıştırma, özdeş `Result.values`
  üretir (kayan nokta yuvarlaması dışında).
- `Provenance` kaydı tüm sürümleri yakalar; herhangi bir sapma tespit edilebilir.

Her bileşenin daha ayrıntılı belgeleri için bkz. [Adli araç seti](../forensic/index.tr.md).
