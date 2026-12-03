# nlp_proj – The Food Hazard Detection Challenge (SemEval-2025 Task 9)

Tento súbor opisuje, čo pribudlo od 1. etapy, čo jednotlivé súbory robia a čo ešte treba dokončiť.

**Odporúčaný postup:** 1. prečítať tento README, 2. prejsť notebook 2. etapy (výsledky sú v ňom uložené), 3. pokračovať časťou „Čo ešte treba spraviť“. Zadanie vyžaduje, aby mal každý člen tímu prehľad o celom projekte. Kritériá hodnotenia sú v `Projektove_zadanie.pdf`; ak v repozitári nie je, vypýtajte si ho v tíme.

## Úloha, dáta a metrika v skratke

- **Úloha:** zo záznamu o stiahnutí potraviny (`title`, `text`) určiť štyri štítky. Podúloha 1: `hazard-category` a `product-category`. Podúloha 2: konkrétny `hazard` (128 tried) a `product` (1 022 tried v trénovacích dátach).
- **Dáta (`data/`):** 5 082 trénovacích, 565 validačných a 997 testovacích záznamov. Trénuje sa iba na trénovacích, validačné slúžia na ladenie, testovacie na záverečné porovnanie.
- **Skóre S:** priemer macro-F1 pre hazard a macro-F1 pre product, pričom product sa počíta iba na záznamoch so správne určeným hazardom. Počíta sa zvlášť pre každú podúlohu.

## Stav 2. etapy

| Kritérium zo zadania | Stav | Kde |
|---|---|---|
| Vlastný prínos | praktická časť hotová | notebook, sekcie 4–5 |
| Návrh a realizácia experimentov | praktická časť hotová | notebook, sekcie 3, 6, 7 |
| Správnosť a primeranosť vyhodnotenia | praktická časť hotová | notebook, sekcie 2, 8 |
| Porovnanie s baseline a interpretácia | praktická časť hotová | notebook, sekcie 8, 9, 11 |
| Záver, diskusia obmedzení, reprodukovateľnosť, kvalita odovzdávky | **treba spraviť** | podklady: sekcia 11 a `run_info.json` |
| Príloha o použití LLM a AI agentov | **treba spraviť** | pozri časť „Čo ešte treba spraviť“ |

Správa (dokumentácia) k 2. etape zatiaľ neexistuje. Notebook obsahuje iba kód, výsledky a krátke komentáre.

## Nové súbory od 1. etapy

### `ModernBERT_MultiTask_Fusion_Food_Hazard.ipynb` – hlavný súbor, začnite tu

Celé riešenie 2. etapy v jednom spustenom notebooku; výsledky sa dajú čítať bez spúšťania.

**Ako riešenie funguje:**
1. Jeden model **ModernBERT-base** číta titulok aj text záznamu (spolu najviac 512 tokenov) a naraz predpovedá všetky štyri štítky. Trénuje sa s 3 seedmi a výsledky sa spájajú (ensemble).
2. **Lexikálny expert:** k predikcii sa primieša LinearSVC z 1. etapy.
3. **Gazetteer:** bonus pre triedu `hazard` alebo `product`, ktorej názov sa nachádza v titulku.
4. **Hierarchické dekódovanie:** kategória a jemný štítok sa vyberajú spoločne, iba z dvojíc známych z trénovacích dát, takže si nikdy neodporujú. Tento krok bol zapnutý vždy, ladila sa iba váha kategórie.

Vyskúšali sme aj logit adjustment a kNN retrieval. Ladenie na validačnej množine ich vyplo, v notebooku ostávajú ako negatívny výsledok.

**Nastavenie finálneho riešenia** (úplné v `run_info.json`):

| Časť | Hodnoty |
|---|---|
| Model | `answerdotai/ModernBERT-base`, mean pooling, 4 lineárne hlavy, súčet 4 cross-entropy strát, dropout 0,1 |
| Tréning | 6 epoch, AdamW, learning rate 5e-5 (enkóder) a 1e-3 (hlavy), weight decay 0,01, warmup 10 %, dávka 8 × 2 kroky akumulácie, seedy 2024, 2025, 2026 |
| Fúzia | váha lexikálneho experta 0,4 (teplota 0,05), bonus za názov v titulku 1,0, váha kategórie pri dekódovaní 1,0; logit adjustment, kNN a bonus za názov v texte = 0 |

**Vykonané experimenty:**
1. Vplyv vstupu: title oproti title+text, pre LinearSVC aj transformer (sekcie 3, 4, 7, 8).
2. Postupné pridávanie a ladenie komponentov fúzie na valid (sekcia 6) a citlivosť na parametre (6.1).
3. Ablácie: kumulatívne a s odobratím jedného komponentu (7, 8.2).
4. Stabilita: 3 seedy, priemer ± odchýlka, porovnanie s ensemble (7, 8).
5. Štatistické porovnanie: párový bootstrap, 1 000 vzoriek (8.1).
6. Analýza chýb a zriedkavých tried (9).

| Sekcia | Obsah |
|---|---|
| 0–2 | konfigurácia, dáta a analýza, ktorá motivuje návrh, metriky |
| 3 | baseline modely: LR organizátorov, LinearSVC z 1. etapy, LinearSVC nad title+text |
| 4 | model a tréning, krivky učenia |
| 5–6 | komponenty fúzie, ich postupné ladenie a citlivosť na parametre |
| 7 | výsledky a ablácie na validačnej množine |
| 8 | **hlavné výsledky na testovacej množine**, bootstrap, ablácie |
| 9 | F1 podľa štítku a početnosti triedy, konzistentnosť, matica zámen, príklady chýb |
| 11 | zhrnutie a obmedzenia (číslo 10 je vynechané, nič nechýba) |
| 12 | uloženie výsledkov |

### `requirements.txt`

Verzie knižníc, s ktorými vznikli výsledky 2. etapy. Nepokrýva notebooky organizátorov s BERT a CICLe.

### `results_stage2/` – výstupy notebooku

Súbory s `valid` / `test` v názve majú rovnakú štruktúru pre obe množiny.

| Súbor | Čo ukazuje |
|---|---|
| `scores_summary.csv` | skóre S všetkých systémov na valid aj test; **hlavná tabuľka do správy** |
| `scores_{valid,test}.csv` | to isté podrobne, s macro-F1 a micro-F1 pre každý štítok |
| `bootstrap_ci_{valid,test}.csv` | 95 % intervaly spoľahlivosti skóre S |
| `bootstrap_paired_{valid,test}.csv` | rozdiel nášho riešenia oproti ostatným systémom (priemer cez bootstrap vzorky, nie presný rozdiel skóre); ak interval obsahuje 0, rozdiel nie je preukázaný |
| `ablation_cumulative_{valid,test}.csv` | skóre po postupnom pridávaní komponentov |
| `ablation_loo_{valid,test}.csv` | skóre po odobratí jedného komponentu z finálneho riešenia |
| `fusion_search_log.csv` | všetky vyskúšané parametre fúzie a ich skóre na valid |
| `consistency_coverage_test.csv` | podiel predikcií, kde kategória sedí s jemným štítkom, a počet rôznych predikovaných tried |
| `predictions_{valid,test}_proposed.csv` | predikcie finálneho riešenia |
| `learning_curves.png` | skóre na valid po epochách, pre každý seed |
| `sensitivity.png` | vplyv jednotlivých parametrov fúzie (červená čiara = zvolená hodnota) |
| `test_scores_ci.png` | porovnanie systémov na teste s intervalmi; **vhodný graf do správy** |
| `confusion_hazard_category_test.png` | matica zámen: LinearSVC z 1. etapy a naše riešenie |
| `run_info.json` | verzie knižníc, parametre, seedy, časy tréningu, hashe dát; podklad pre reprodukovateľnosť |
| `cache/*.npz` | uložené výstupy 4 tréningov (logity a embeddingy, nie váhy modelu), spolu asi 90 MB; umožňujú spustiť notebook bez tréningu |

Tabuľky F1 podľa početnosti triedy (9.2) a príklady chýb (9.5) sú iba v notebooku, nie v CSV.

Súbory z 1. etapy (`LinearSVC_Food_Hazard_Baseline.ipynb`, `results_linearsvc/`, `submission/`, obe PDF) sa nezmenili.

## Hlavné výsledky (testovacia množina, skóre S)

| Systém | Podúloha 1 | Podúloha 2 |
|---|---|---|
| LR organizátorov (title) | 0,484 | 0,129 |
| LinearSVC, 1. etapa (title) | 0,674 | 0,375 |
| LinearSVC (title+text) | 0,709 | 0,393 |
| ModernBERT iba nad titulkom (1 seed) | 0,635 | 0,335 |
| ModernBERT title+text bez fúzie (ensemble) | 0,749 | 0,446 |
| **Navrhované riešenie (ensemble)** | **0,782** | **0,457** |

**Na čo si dať pozor pri písaní správy:**
- Zlepšenie oproti LR aj obom LinearSVC je štatisticky preukázané. **Zlepšenie samotnou fúziou** oproti ModernBERT title+text **preukázané nie je**: rozdiel skóre v tabuľke je +0,033 / +0,010, priemer cez bootstrap +0,024 / +0,007 a interval obsahuje 0.
- Najviac pomohlo hierarchické dekódovanie v podúlohe 1 (0,744 → 0,782). Lexikálny expert pomáha jednotlivým seedom, ensemble nie: bez neho má ensemble na teste v podúlohe 2 dokonca 0,462.
- LR v podúlohe 1 je v správe z 1. etapy uvedené ako 0,483, tu 0,484 (presne 0,48386). V správe použite jednu hodnotu.
- Chyby v `hazard` na teste: naše riešenie 157 z 997, LinearSVC z 1. etapy 344. Najslabší štítok je `product` (macro-F1 0,319); 82 produktov z testu v trénovacích dátach chýba, takže ich žiadny z modelov nemôže predpovedať.
- Predikcie kategórie a jemného štítku si neodporujú v 100 % prípadov, pri LinearSVC z 1. etapy v 90 % (hazard) a 81 % (product).
- **Netvrďte, že použitie ModernBERT je na tejto úlohe nové.** Správa z 1. etapy uvádza súťažné riešenia PuerAI (ModernBERT) aj Wang a Zhang (okrem iného ModernBERT + LinearSVC). Treba ich citovať. Vlastný prínos opíšte ako konkrétnu kombináciu: spoločný model pre 4 štítky, fúzia s LinearSVC a gazetteerom, hierarchické dekódovanie a ablácie vrátane negatívnych výsledkov.
- Výsledok je pod najlepšími systémami súťaže (0,8223 / 0,5473 podľa správy z 1. etapy).
- Hlavné porovnanie robte na **teste**. Na valid sa ladili parametre, preto sú tamojšie hodnoty nášho riešenia optimistické. Podľa testu sa nič nevyberalo.
- Bodové skóre môže ležať mimo bootstrap intervalu (napr. LR v podúlohe 2). Bootstrap macro-F1 je pri zriedkavých triedach vychýlený, pozri poznámku v sekcii 8.1.
- Ďalšie obmedzenia (3 seedy, skracovanie textu, chýbajúce porovnanie so 4 samostatnými modelmi) sú v sekcii 11.

## Spustenie

Potrebujete Python 3.12. Balíky nainštalujete v koreni projektu, odkiaľ spúšťajte aj notebook:

```
pip install -r requirements.txt
```

Notebook otvorte vo VS Code alebo v prehliadači (vtedy doinštalujte `jupyterlab`).

- **S priečinkom `results_stage2/cache/`:** tréning sa preskočí a GPU netreba. Najdlhšie trvá LinearSVC nad title+text (asi 7 minút na CPU).
- **Bez neho alebo s `FORCE_RETRAIN = True`:** model sa trénuje odznova, 70–80 minút na RTX 4070 Laptop (8 GB). Výsledky sa môžu mierne líšiť, tréning na GPU nie je bitovo deterministický.
- Spustenie **prepíše** súbory v `results_stage2/`.

## Čo ešte treba spraviť

### 1. Správa k 2. etape

Návrh kapitol a podklady:

| Kapitola | Podklady |
|---|---|
| Návrh riešenia a jeho zdôvodnenie | úvod notebooku, sekcie 1.1, 4, 5 |
| Návrh experimentov | zoznam experimentov vyššie, metodika v úvode notebooku |
| Výsledky a štatistické vyhodnotenie | sekcie 7, 8; `scores_summary.csv`, `bootstrap_paired_test.csv`, `test_scores_ci.png` |
| Porovnanie s baseline, ablácie, analýza chýb | sekcie 8, 9; `ablation_*_test.csv`, `confusion_hazard_category_test.png` |
| Záver, obmedzenia, reprodukovateľnosť | sekcia 11, `run_info.json`, `requirements.txt`, časť „Spustenie“ |

Nové zdroje na citovanie (ostatné sú v literatúre správy z 1. etapy):
- Warner et al. (2024): *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* (ModernBERT), arXiv:2412.13663.
- Menon et al. (2021): *Long-tail learning via logit adjustment*, ICLR 2021, arXiv:2007.07314.

### 2. Záver a diskusia obmedzení

Obmedzenia, ktoré treba uviesť: ladenie na validačnej množine; iba 3 seedy a jeden počítač; skracovanie na 512 tokenov (asi 25 % záznamov je dlhších); chýbajúce porovnanie so 4 samostatnými transformermi; neznáme produkty sa nedajú predpovedať; prínos samotnej fúzie nie je štatisticky preukázaný.

### 3. Overenie reprodukovateľnosti

1. Na inom počítači vytvoriť čisté prostredie s Pythonom 3.12 a nainštalovať `requirements.txt`.
2. Spustiť celý notebook s priečinkom `results_stage2/cache/`.
3. Skontrolovať, že sekcia 3 neskončí chybou (overuje zhodu s 1. etapou) a že navrhované riešenie má na teste približne 0,782 / 0,457.
4. Výsledok a použitý počítač zapísať do správy. Toto overenie zatiaľ nikto neurobil. S cache sa neoveruje samotný tréning, na to treba `FORCE_RETRAIN = True` a GPU.

### 4. Príloha o použití LLM a AI agentov

Zadanie vyžaduje nástroj alebo model, účel, prompty a relevantné výstupy; limit strán sa na prílohu nevzťahuje. `AI_prompty 1.pdf` pokrýva iba 1. etapu, dá sa použiť rovnaká štruktúra. Údaje k 2. etape:

- **Nástroj:** Claude Code, **model:** Claude Opus 5.5.
- **Účel:** návrh a implementácia riešenia, spustenie experimentov, vyhodnotenie a komentáre v notebooku, `requirements.txt`, tento README.
- **Relevantné výstupy:** `ModernBERT_MultiTask_Fusion_Food_Hazard.ipynb`, `results_stage2/`, `requirements.txt`, `README.md`.
- **Prompty:** v repozitári nie sú. Treba ich získať od člena tímu, ktorý s Claude Code pracoval.
- Doplňte aj všetky ďalšie nástroje, ktoré použijete pri písaní správy.

### 5. Odovzdávka

Skontrolovať, že na GitHube sú `README.md`, `requirements.txt`, notebook 2. etapy a celý priečinok `results_stage2/` vrátane `cache/`. Priečinok `.claude/` tam nepatrí.

### Nepovinné: bonus (najviac 15 bodov)

Najdostupnejšia možnosť je nezávislá reprodukovateľnosť: osoba **mimo tímu** spustí projekt v čistom prostredí iba podľa dokumentácie a dosiahne hlavné výsledky v stanovenej tolerancii. Ďalšie možnosti sú v zadaní.
