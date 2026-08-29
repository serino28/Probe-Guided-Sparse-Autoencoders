# Auto-interpretability G-SAE su Leonardo — istruzioni

Obiettivo: eseguire la pipeline di auto-interpretabilità (extract → explain →
merge → recall → embedding) per la condizione **G-SAE** su tutte le 16 celle
(2 famiglie × 2 domini × 4 layer), come già fatto per base/β=0/ProbeSAE.

Gli output **non** sovrascrivono i run esistenti: i file portano il tag `gsae`
(`results/{domain}/{family}_autointerp/{family}_L{layer}_gsae_*.json`).

---

## 1. Cosa trasferire da locale a Leonardo

### a) I 16 checkpoint G-SAE (≈ 13 GB)
```bash
# da locale (questa macchina), verso Leonardo:
rsync -avP \
  models/toxicity/gemma/*_GSAE.pt models/toxicity/llama/*_GSAE.pt \
  models/sentiment/gemma/*_GSAE.pt models/sentiment/llama/*_GSAE.pt \
  <utente>@login.leonardo.cineca.it:'$WORK/probesae/models/<...>/'
# (mantieni la stessa struttura models/{domain}/{family}/)
```
Più semplice, preservando i path:
```bash
rsync -avPR models/*/*/*_GSAE.pt <utente>@login.leonardo.cineca.it:'$WORK/probesae/'
```

### b) Il codice autointerp aggiornato (branch gsae)
File modificati per supportare `gsae`:
- `autointerp/extract_features.py`  (risoluzione checkpoint + choices)
- `autointerp/run_autointerp.py`    (choices)
- `autointerp/score_embedding.py`   (choices)
- `autointerp/score_recall.py`      (choices)
- `scripts/autointerp_gsae.sbatch`  (nuovo job)

Sincronizzali (o fai `git pull` se Leonardo punta al repo aggiornato):
```bash
rsync -avP autointerp/ scripts/autointerp_gsae.sbatch \
  <utente>@login.leonardo.cineca.it:'$WORK/probesae/'
```

### c) Attivazioni cached
Le attivazioni sotto `data_raw/` dovrebbero essere già su Leonardo dai run
precedenti. Verifica che ci siano i file usati dall'estrazione (test set + OOD).

---

## 2. Validazione rapida (1 cella, modalità test)

Prima del run completo, verifica end-to-end su una sola cella (3 feature):
```bash
cd $WORK/probesae && source .venv/bin/activate
python -m autointerp.run_autointerp \
    --family gemma --domain toxicity --condition gsae --layers 13 --test
```
Deve produrre i file `*_gsae_*_TEST.json` senza errori (richiede backend LLM attivo).

---

## 3. Backend LLM

Come per i run precedenti: o un server **vLLM** (vedi `scripts/vllm.sbatch`,
salva l'IP in `scripts/head_node_ip.txt`) oppure le credenziali **Azure** in `.env`.
Lo sbatch rileva automaticamente vLLM se `head_node_ip.txt` esiste, altrimenti usa Azure.

---

## 4. Run completo

```bash
sbatch scripts/autointerp_gsae.sbatch
```
Equivale a (tutte le 16 celle G-SAE, pipeline completa):
```bash
python -m autointerp.run_autointerp --condition gsae --top_k 50 --workers 10
```
La pipeline è **ripartibile**: ogni step salta i file già completi, quindi un
riavvio riprende da dove si era interrotto.

---

## 5. Output da recuperare

```
results/{domain}/{family}_autointerp/{family}_L{layer}_gsae_embedding_scores.json
results/{domain}/{family}_autointerp/{family}_L{layer}_gsae_recall_scores.json
results/{domain}/{family}_autointerp/{family}_L{layer}_gsae_explanations.json
```
Riportali in locale (rsync inverso) per generare il confronto a 4 condizioni
accanto a base/β=0/ProbeSAE.

---

## Note
- Il tag `gsae` nei nomi file garantisce che non si sovrascrivano i risultati
  esistenti di base/β=0/ProbeSAE.
- `--condition gsae` da solo (senza `--family/--domain`) processa tutte le celle.
- Top-50 feature come gli altri run (coerente con il TopK k=50 di LLaMA).
