# Zadání semestrálního projektu — A9

**Česky:** Doladění vnořovacího modelu pro rozpoznávání intentů v češtině a jeho kvantizace pro nasazení na CPU a GPU

**Anglicky:** Fine-tuning and Quantization of an Embedding Model for Czech Intent Recognition on CPU and GPU

Semestrální projekt (zimní semestr 2026/27, 4 měsíce, úvodní část od 1. 10. 2026) je první polovinou bakalářské práce; navazující bakalářská práce (dalších 4 měsíce, letní semestr 2026/27) na jeho výsledcích staví. Nové zadání A9, závislé na A1 (agentic-admin-app-assignments.md).

Zatím nealokováno. Úroveň: bakalářská práce, Track B (projekt v zimě → práce v létě).

## 1. Popis projektu

### Verze pro formulář — 94 slov.

Agentní asistent musí u každého požadavku nejprve rozhodnout, o jaký typ dotazu jde, a podle toho zvolit postup a nástroje. Volat velký jazykový model na každé takové rozhodnutí je pomalé a drahé; levnější cestou je malý vnořovací (embedding) model s klasifikační hlavou, který rozhodne v řádu jednotek milisekund. Hotové vnořovací modely jsou však trénovány převážně na angličtině a na češtině ztrácejí přesnost. Projekt sestaví českou evaluační sadu intentů, změří na ní základní model, doladí jej na české intenty, porovná přesnost obou variant a následně model kvantizuje a změří poměr mezi zrychlením a poklesem přesnosti na CPU i GPU.

### Rozšířený popis (pracovní podklad, nejde do formuláře)

Orchestrační smyčka agentního administrativního asistenta (zadání A1) provádí u každého příchozího požadavku rozpoznání intentu — rozhodnutí, zda jde o dotaz do firemní znalostní báze, o dotaz nad strukturovanými daty, o požadavek na akci, o dotaz mimo rozsah systému a podobně — a podle výsledku volí Skill, nástroje a způsob zpracování. V A1 je toto rozhodnutí řešeno pragmaticky, promptem uvnitř agentní smyčky. To je funkční, ale stojí jedno volání velkého modelu na každý krok, tedy stovky milisekund latence a nezanedbatelnou cenu, a chování je obtížně kalibrovatelné a regresně testovatelné.

Alternativou je klasifikátor nad vnořeními: malý vnořovací model převede text požadavku na vektor a nad tímto vektorem rozhoduje lehká klasifikační hlava (lineární model, centroidní nebo k-NN klasifikátor). Takový klasifikátor běží v jednotkách milisekund, dá se nasadit na CPU bez akcelerátoru, vydává pravděpodobnosti tříd (a tedy i použitelné prahy pro odmítnutí) a nové intenty lze přidávat bez přetrénování celého modelu. Cenou je nutnost mít trénovací a evaluační data a citlivost na jazyk: běžně dostupné vnořovací modely jsou optimalizovány pro angličtinu a na krátkých českých formulacích s diakritikou, hovorovými obraty a odbornými zkratkami měřitelně zaostávají.

Náplní semestrálního projektu je proto celý řetězec od dat k nasaditelnému modelu: student se seznámí se základy vnořovacích modelů a s navazujícími úlohami (vyhledávání, podobnost, shlukování a zejména klasifikace — rozpoznávání intentů), vybere a zdůvodní výchozí vnořovací model z rodiny Google EmbeddingGemma, sestaví českou datovou sadu intentů odpovídající doméně A1 a změří na ní základní linie. Poté model doladí pomocí nástroje Unsloth (LoRA nad SentenceTransformer, kontrastní ztrátová funkce typu MultipleNegativesRankingLoss) a porovná přesnost doladěného modelu se základním. Ve druhém kroku prostuduje kvantizační techniky a vyhodnotí, které z nich mají smysl pro nasazení na CPU (dynamická i statická celočíselná kvantizace přes ONNX Runtime, formáty GGUF v llama.cpp) a které pro GPU (FP16/BF16, celočíselné jádra, případné zkrácení vnoření podle Matryoshka reprezentace), zvolené varianty vyrobí a změří kompromis mezi zrychlením a poklesem přesnosti.

Výstupy — datová sada, srovnávací měření a kvantizovaný model s doloženým profilem latence/přesnosti — se stávají analytickými a experimentálními kapitolami navazující bakalářské práce, v níž student komponentu implementuje jako službu rozpoznávání intentů a integruje ji do orchestrátoru A1.

## 2. Požadavky na projekt

### Verze pro formulář — 99 slov.

1. Analyzujte vnořovací modely a jejich využití v klasifikaci; porovnejte uvažované klasifikační hlavy a vyberte s odůvodněním výchozí model a architekturu klasifikátoru.
2. Sestavte českou datovou sadu intentů: ≥40 intentů, ≥1200 anotovaných výpovědí a ≥200 výpovědí mimo rozsah, s anotačním manuálem a rozdělením train/dev/test.
3. Změřte přesnost základního modelu, doluďte jej pomocí Unsloth na české intenty a obě varianty porovnejte vůči řídké základní linii.
4. Analyzujte kvantizační techniky vhodné pro CPU a pro GPU, vybrané varianty vyrobte a změřte zrychlení, spotřebu paměti a pokles přesnosti.
5. Výsledky a plán práce zpracujte do technické zprávy.

### Rozšířené požadavky (pracovní podklad, nejde do formuláře)

#### 2.1 Analýza

- Analyzujte principy vnořovacích (embedding) modelů — enkodérová architektura, agregace do vektoru věty, kontrastní trénování, míry podobnosti, vícejazyčnost a Matryoshka reprezentace — a navazující úlohy, které nad vnořeními stojí (vyhledávání, podobnost, shlukování, klasifikace).
- Pro úlohu rozpoznávání intentu porovnejte uvažované klasifikační hlavy: podobnost k textu návěští (zero-shot), centroidní klasifikátor, k-NN, lineární model (logistická regrese / SVM) nad zmrazenými vnořeními a doladění enkodéru.
- Porovnejte dostupné vícejazyčné vnořovací modely (google/embeddinggemma-300m a novější EmbeddingGemma, multilingual-e5, bge-m3, Qwen3-Embedding-0.6B, případně český Seznam RobeCzech jako referenci) podle přesnosti na češtině, velikosti, latence, licence a nasaditelnosti.
- Vyberte výchozí model a architekturu klasifikátoru a volbu zdůvodněte; z výsledků analýzy odvoďte funkční, přesnostní, latenční a provozní požadavky na komponentu rozpoznávání intentu.

#### 2.2 Datová sada

- Navrhněte taxonomii intentů odpovídající rozsahu asistenta A1 (minimálně 40 intentů pokrývajících dotazy do znalostní báze, dotazy nad strukturovanými daty, dotazy nad e-mailovou agendou, požadavky na akci, upřesňující a společenské obraty) a sestavte českou anotovanou datovou sadu: nejméně 1200 výpovědí rozdělených do těchto intentů a nejméně 200 výpovědí mimo rozsah (out-of-scope).
- Sadu složte z veřejných vícejazyčných sad intentů s českou částí (MASSIVE, případně překlad CLINC150 nebo Banking77 s kontrolou kvality) a z doménové části vygenerované nad syntetickým firemním podkladem projektu.
- Vytvořte anotační manuál, rozdělení train/dev/test se stratifikací podle intentu a zdokumentovaný, reprodukovatelný generátor doménové části; u části sady změřte mezianotátorskou shodu na vzorku anotovaném druhou osobou.

#### 2.3 Základní linie a doladění

- Změřte na testovací množině základní vnořovací model ve dvou režimech (zero-shot podobnost k popisu intentu a lineární hlava nad zmrazenými vnořeními) a porovnejte jej s řídkou základní linií (TF-IDF s lineárním modelem) a s promptovaným velkým jazykovým modelem jako referenční horní hranicí.
- Poté model doluďte pomocí nástroje Unsloth (LoRA nad FastSentenceTransformer, kontrastní ztrátová funkce nad trojicemi dotaz–pozitivní–negativní příklad, dávkový vzorkovač bez duplicit) na trénovací části české sady a doladěnou variantu změřte na téže testovací množině.
- Reportujte přesnost (accuracy), precision, recall a F1 po třídách i makro-průměrem, matici záměn, přesnost a pokrytí detekce out-of-scope při zvoleném prahu a očekávanou kalibrační chybu.
- Měřte rovněž chování při málu dat (5, 10 a 30 příkladů na intent), protože to je realistický provozní režim při přidávání nového intentu.

#### 2.4 Kvantizace a měření rychlosti

- Analyzujte kvantizační techniky použitelné pro vnořovací modely a rozhodněte, které mají smysl pro nasazení na CPU (dynamická celočíselná kvantizace, statická kvantizace s kalibrační sadou, formáty GGUF v llama.cpp, export do ONNX Runtime) a které pro nasazení na GPU (FP16/BF16, 8bitová a 4bitová kvantizace vah, kvantizace při trénování), a vyhodnoťte i zkrácení dimenze vnoření podle Matryoshka reprezentace jako samostatnou osu zrychlení.
- Nejméně tři kvantizované varianty doladěného modelu vyrobte a na stejné testovací množině a stejném hardwaru změřte propustnost (výpovědí za sekundu), latenci p50 a p95 pro dávku o velikosti 1 a 32, spotřebu operační a grafické paměti, velikost modelu na disku a pokles přesnosti vůči nekvantizované doladěné variantě.
- Výsledky zpracujte do tabulky kompromisu rychlost–paměť–přesnost a doporučte jednu variantu pro CPU a jednu pro GPU, včetně zdůvodnění vůči latenčním požadavkům z bodu 1.

#### 2.5 Rozhraní

- Navrhněte strojově čitelný záznam IntentPrediction (návěští intentu, pravděpodobnosti tříd, spolehlivost, příznak out-of-scope, verze modelu a kvantizační varianty, doba výpočtu) a dohodněte jej s vlastníkem orchestrační vrstvy A1 tak, aby odpovídal schématu trasování aplikace a dal se použít jako vstup pro výběr Skillu.

#### 2.6 Zpráva

- Výsledky analýzy, datovou sadu, srovnávací a kvantizační měření a z nich plynoucí návrhová rozhodnutí zpracujte do technické zprávy a formulujte plán implementační a evaluační části bakalářské práce.

## 3. Literatura

1. Google DeepMind. EmbeddingGemma: Powerful and Lightweight Text Representations. 2025. <https://arxiv.org/abs/2509.20354>
2. Unsloth. Fine-tuning Embedding Models with Unsloth. Dokumentace, 2026. <https://unsloth.ai/docs/basics/embedding-finetuning>
3. Reimers, N., Gurevych, I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019. <https://arxiv.org/abs/1908.10084>
4. Wang, L. et al. Multilingual E5 Text Embeddings: A Technical Report. 2024. <https://arxiv.org/abs/2402.05672>
5. Chen, J. et al. BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings. ACL 2024. <https://arxiv.org/abs/2402.03216>
6. Muennighoff, N. et al. MTEB: Massive Text Embedding Benchmark. EACL 2023. <https://arxiv.org/abs/2210.07316>
7. Kusupati, A. et al. Matryoshka Representation Learning. NeurIPS 2022. <https://arxiv.org/abs/2205.13147>
8. FitzGerald, J. et al. MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages. ACL 2023. <https://arxiv.org/abs/2204.08582>
9. Larson, S. et al. An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction (CLINC150). EMNLP 2019. <https://arxiv.org/abs/1909.02027>
10. Casanueva, I. et al. Efficient Intent Detection with Dual Sentence Encoders (Banking77). NLP4ConvAI 2020. <https://arxiv.org/abs/2003.04807>
11. Zhang, J. et al. Discriminative Nearest Neighbor Few-Shot Intent Detection. EMNLP 2020. <https://arxiv.org/abs/2010.13009>
12. Hu, E. et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. <https://arxiv.org/abs/2106.09685>
13. Dettmers, T. et al. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023. <https://arxiv.org/abs/2305.14314>
14. Jacob, B. et al. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR 2018. <https://arxiv.org/abs/1712.05877>
15. Dettmers, T. et al. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. NeurIPS 2022. <https://arxiv.org/abs/2208.07339>
16. Frantar, E. et al. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. ICLR 2023. <https://arxiv.org/abs/2210.17323>
17. Lin, J. et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. MLSys 2024. <https://arxiv.org/abs/2306.00978>
18. Zafrir, O. et al. Q8BERT: Quantized 8Bit BERT. EMC2 @ NeurIPS 2019. <https://arxiv.org/abs/1910.06188>
19. Straka, M. et al. RobeCzech: Czech RoBERTa, a Monolingual Contextualized Language Representation Model. TSD 2021. <https://arxiv.org/abs/2105.11314>
20. Guo, C. et al. On Calibration of Modern Neural Networks. ICML 2017. <https://arxiv.org/abs/1706.04599>

## 4. Soulad s pokyny

| Direktiva | Splněna |
| --- | --- |
| **Technicky definovaný softwarový / výzkumný cíl na úrovni bakalářského studia** | Popis projektu + body 1–6: klasifikace textu nad vnořeními, doladění enkodéru pomocí LoRA, post-training kvantizace, měření latence; bez výzkumných prvků (nová ztrátová funkce, nová kvantizační metoda, trénování od nuly) |
| **Analýza dostupných metod a technologií, výběr nejvhodnějšího, identifikace požadavků** | Bod 1 — porovnání vnořovacích modelů a klasifikačních hlav podle daných kritérií, zdůvodněný výběr a odvození požadavků; bod 4 — analýza kvantizačních technik zvlášť pro CPU a GPU se zdůvodněným doporučením |
| **Konkrétní kreativní komponenta (navrhni, formalizuj, naprogramuj)** | Bod 2 (navrhni taxonomii intentů, sestav sadu, zdokumentovaný generátor), bod 3 (naprogramuj trénovací a evaluační pipeline a doluď model), bod 4 (vyrob kvantizované varianty a měřicí harness), bod 5 (navrhni záznam IntentPrediction) |
| **Měřitelné empirické zhodnocení na specifikované datové sadě a porovnání vůči stavu před řešením** | Body 3 a 4 — pojmenovaná sada (≥40 intentů, ≥1200 výpovědí, ≥200 mimo rozsah), pojmenované metriky (accuracy, makro-F1 a F1 po třídách, matice záměn, OOS precision/recall, kalibrační chyba, propustnost, latence p50/p95, paměť, velikost modelu) a tři explicitní porovnání: doladěný vs. základní model, oba vs. řídká základní linie a promptovaný LLM, kvantizované varianty vs. nekvantizovaná doladěná varianta |
| **Výstupy jednoznačně vyhodnotitelné komisí i bez vedoucího** | Každý bod je samostatně kontrolovatelný artefakt: tabulka porovnání modelů a hlav s výběrem, zveřejněná datová sada s anotačním manuálem a generátorem, tabulka přesnosti základní vs. doladěné varianty, tabulka kompromisu rychlost–paměť–přesnost pro kvantizované varianty, schéma IntentPrediction, technická zpráva |

### Rozsah zadání a omezení formuláře

Rozsah zadání (body 1–6): přibližně 3 400 znaků. Oficiální formulář snese řádově 1 000 znaků (srov. kupka-assignment.md), takže pro formulář je potřeba zkrácená verze: vypustit výčty uvažovaných modelů v bodě 1, výčet zdrojových datových sad v bodě 2 a výčet položek záznamu v bodě 5 (patří do technické zprávy) a ponechat jen čísla datové sady, metriky, počet kvantizovaných variant a jmenovaná porovnání — ty ve zadání zůstat musí, protože na nich stojí soulad s body 2 a 4 pokynů.

## 5. Vztah k ostatním zadáním

### Vůči A1 (Kupka, MSc)

A1 má rozpoznávání intentu uvnitř agentní smyčky jako prompt a explicitně nemá v rozsahu samostatně trénovaný model ani kalibrační studii. A9 tento krok vyjímá a nahrazuje levnou komponentou: A1 zůstává referenční základní linií (promptovaný model jako klasifikátor intentu), A9 proti ní měří. Od A1 přebírá jako dané taxonomii Skillů a schéma trasování (zmrazeno v polovině listopadu 2026) a dodává záznam IntentPrediction tak, aby do tohoto schématu zapadl. Do doby zmrazení pracuje student proti rozhraní a stubům.

### Vůči A7 (Gornyitzka, BSc)

Obě zadání dolaďují malý klasifikátor nad textem a potkávají se metodicky (anotovaná sada, kalibrace, F1, latence), ale míří na jinou osu: A7 rozhoduje o bezpečnosti vstupu a výstupu a jeho sada je adversariální, A9 rozhoduje o typu požadavku a jeho sada je doménová a česká. Sdílet mohou měřicí harness latence a metodiku kalibrace; datové sady ani modely se nepřekrývají.

### Co zůstává bakalářské práci (druhé 4 měsíce)

Implementace komponenty rozpoznávání intentu v monorepu Insight jako služby (vystavené buď jako nativní volání, nebo jako MCP server) s nasazeným kvantizovaným modelem a prahy pro out-of-scope, integrace do orchestrační smyčky A1 jako krok předřazený výběru Skillu, postup pro přidání nového intentu bez přetrénování celého modelu (rozšíření klasifikační hlavy, požadovaný počet příkladů), hierarchická nebo víceznačná klasifikace u požadavků pokrývajících více intentů, mechanismus pro zachycení odchylky rozdělení dat v provozu a závěrečné vyhodnocení na úrovni celé aplikace: přesnost výběru Skillu, počet kroků, latence a cena na zlaté sadě A1 se zapnutou a vypnutou komponentou, proti promptovanému modelu v roli klasifikátoru intentu.
