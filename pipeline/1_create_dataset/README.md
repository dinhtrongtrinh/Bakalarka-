# Create the Czech intent dataset

The first stage of the pipeline prepares a labelled dataset for Czech customer intent classification in the Alza customer support domain. The existing dataset is stored in `raw/` and can be used directly without calling any generative model or downloading data again.

## Files

| File | Purpose |
| --- | --- |
| [intents_tree.py](intents_tree.py) | Defines the hierarchical taxonomy: five customer support categories, 56 customer intents and the out-of-scope (OOS) class. |
| [generate_dataset.py](generate_dataset.py) | Generates synthetic Czech customer messages through OpenAI-compatible APIs and checks responses before saving them. |
| [oos_scraper.py](oos_scraper.py) | Exports 200 Czech questions from CS SQuAD as OOS examples. |
| [config.py](config.py) | Generator configuration: provider selection, message counts, word limits and API credential environment variables. |
| [annotation_manual.md](annotation_manual.md) | Czech annotation guidelines, including all intent definitions, examples and decision rules for ambiguous cases. |
| [annotation_manual_en.md](annotation_manual_en.md) | English version of the guidelines with the original Czech example utterances. |
| [raw/](raw/) | Existing JSONL dataset used by the subsequent stages. |

## Dataset composition

| Source | Model or dataset identifier | Customer messages | OOS messages |
| --- | --- | ---: | ---: |
| Claude | `claude-haiku-5-5` | 560 | 0 |
| Gemini | `gemini-3.8-flash` | 560 | 0 |
| OpenAI | `gpt-4o-mini` | 560 | 0 |
| CS SQuAD | `fewshot-goes-multilingual/cs_squad-3.0` | 0 | 200 |
| **Total** | | **1,680** | **200** |

The 1,880 utterances cover 57 classification labels, including OOS. Each of the 56 customer intents has 30 synthetic utterances: ten from each of the three generators. The taxonomy is based on the Alza customer support categories.

| Main category | Customer intents | Utterances |
| --- | ---: | ---: |
| Orders and payments | 11 | 330 |
| Services | 18 | 540 |
| Warranty claims and returns | 9 | 270 |
| My account | 6 | 180 |
| Other | 12 | 360 |
| Out-of-scope (OOS) | 1 | 200 |

## Generation and validation

The generator uses the intent's title, description, main category and its description to construct a prompt. The system prompt instructs the model to generate synthetic Czech customer messages from the customer's perspective, avoid real personal information and return JSON rather than support responses.

With `SENTENCES_PER_INTENT = 10`, two messages are requested for each of the five styles:

- `formal`: polite, standard Czech;
- `colloquial`: informal Czech;
- `no_diacritics`: Czech written using ASCII characters only;
- `conversational`: natural customer conversation;
- `urgent`: impatient or urgent requests.

The response must be a JSON object with exactly those five keys and lists of strings as values. For each intent, the generator:

1. Calculates how many messages are still needed for each style.
2. Requests those messages, including previously accepted examples in the prompt to discourage duplication.
3. Parses the JSON response and normalises whitespace.
4. Checks that each utterance contains letters and satisfies the configured word limits; ASCII is additionally required for `no_diacritics`.
5. Rejects duplicates within the intent using a normalised fingerprint that ignores case, diacritics, most punctuation and changes to numeric values.
6. Repeats until all style quotas are filled or the generation-round limit is reached.
7. Writes the accepted messages in style order as JSONL records.

The style categories are used during generation but are not stored as separate fields. Automatic checks do not verify semantic intent accuracy, linguistic style (except the ASCII requirement), or the absence of personal information.

The existing provider files were generated using the earlier implementation. The rewritten generator retains the main approach, output schema and five style quotas but uses a shorter English-language prompt. The previous generator had more detailed instructions about natural situations, avoiding repetitive templates and varying sentence structure. The new parser also requires plain JSON, whereas the old parser accepted JSON in Markdown code fences.

### Configuration and compatibility

- The existing synthetic dataset was generated with a 15–60 word limit. The current configuration uses the same range.
- The current generator traverses all 57 leaf intents, including `oos`. With ten utterances per intent, a complete new run would therefore produce 570 records per provider, rather than the 560 customer records in the existing files. The split scripts discard synthetic OOS records from provider files and use the dedicated CS SQuAD OOS file.
- The rewritten generator's validation and serialization were checked offline against all 1,680 existing customer messages using the 15–60 word configuration and the original style ordering (two records per style). All messages passed the length, letter and applicable ASCII checks; all serialized records matched the stored JSON objects. No API requests were made. Exact regeneration of the utterances or their semantic distribution has not been tested or guaranteed.

## Out-of-scope data

The OOS export uses the `train` split of the Czech CS SQuAD dataset, shuffles it with seed 42, selects the first 200 records, and assigns the label `oos`. Each record contains the original question text. These are general questions outside the customer-support domain, rather than synthetic customer messages.

## Record format

Each line in a JSONL file contains one JSON object. A customer record contains:

```json
{
  "text": "Dobrý den, k objednávce mi stále nepřišla faktura, můžete mi ji prosím zaslat na e-mail?",
  "intent_id": "order_invoice_request",
  "main_intent": "orders_and_payments",
  "provider": "claude",
  "model": "claude-haiku-5-5"
}
```

The example is illustrative. The OOS records contain only `text`, `intent_id` and `main_intent`, with the latter two values set to `oos` and `out_of_scope`, respectively.

## Quality and limitations

A read-only check of the stored data found:

- 1,680 customer messages satisfying the 15–60 word limit;
- 200 OOS questions;
- no exact or normalised duplicate texts across the 1,880 records;
- valid intent identifiers and matching parent categories.

The annotation manuals specify guidelines for reviewing the labels and distinguishing similar intents. They were prepared after the synthetic dataset was generated. The existing data have not been independently reannotated under the manual, and inter-annotator agreement was not measured.

The data are synthetic, and some closely related intent classes may be difficult to distinguish from text alone. The generated customer messages average approximately 36.1 words, while the OOS questions average 7.4 words; a classifier may therefore exploit length or source differences rather than intent semantics. The current domain is Alza customer support, not the administrative assistant domain A1 described in the expanded project assignment.

## Use the existing dataset

For the subsequent pipeline stages, use the existing files in `raw/`. There is no need to run either dataset-generation script again. Both stratified random and held-out-generator splits are already available in [2_split_dataset](../2_split_dataset/README.md).

### Optional regeneration

Only if intentionally creating new data, set up the Python environment with `bash setup_venv.sh`, select a provider in `config.py`, and supply its API key through an environment variable. Do not commit credentials to the repository.

From the repository root:

```bash
.venv/bin/python pipeline/1_create_dataset/generate_dataset.py
```

The current generator refuses to start if a completed file for the selected provider and model already exists. The `OVERWRITE` configuration option is not used by the rewritten script. It writes to a new `.partial.jsonl` file first, then renames it to the final filename after successful completion. An existing partial file will also prevent the run from starting. Do not remove or replace the existing datasets unless intentionally creating a new dataset version.

The separate OOS export can be run with:

```bash
.venv/bin/python pipeline/1_create_dataset/oos_scraper.py
```

Unlike the synthetic generator, this script overwrites `raw/dataset_OOS.jsonl`. Running it is unnecessary when using the stored dataset.
