# Data dictionary

## Archived experiment records

The file `data/recorded_experiments.json` contains archived results from the original notebook. No unrecorded intermediate outputs are fabricated.

| Record | Description |
|---|---|
| tokenizer_example | Input text, GPT-2 token IDs, and attention mask |
| generation_samples | Three printed GPT-2 Medium continuations, each with original prompt, ID, temperature, and continuation only |
| round_trips | Language code, source English idiom, translated text, and back-translated English text |
| speech_control | Original test sentence and final Whisper transcription |
| end_to_end | Prompt, GPT-2 prose, and final transcription; intermediate translation text was not saved |
| temperature_note | Documentation that low/high-temperature outputs were not preserved |

The MP3 is extracted from the original notebook's audio display. The historical narrative is unverified generative model output.

## Lexical comparison table

| Field | Meaning |
|---|---|
| experiment | Translation round trip, speech control, or full pipeline |
| label | Language or experiment label |
| reference_words | Normalized number of reference words |
| output_words | Normalized number of output words |
| substitutions | Word replacements along a minimum-edit alignment |
| deletions | Reference words removed |
| insertions | Output words added |
| edit_distance | Minimum sum of these three edits |
| normalized_word_edit_rate | Edit distance divided by reference length; null if reference is empty |

Normalization uses Unicode NFKC, case folding, punctuation-insensitive word tokenization, and explicit equivalence between “you're” and “you are.” Edit traceback prefers diagonal steps, then deletions, then insertions; alternate optimal alignments may produce different edit breakdowns. The resulting rate may exceed one if insertions are substantial.

## Generation statistics

| Field | Meaning |
|---|---|
| id | Continuation identifier |
| temperature | Sampling temperature |
| word_count | Number of normalized continuation words after prompt removal |
| unique_words | Number of unique normalized words |
| type_token_ratio | Unique words divided by words |
| repeated_bigram_occurrences | Number of occurrences of each adjacent pair beyond its first appearance, summed over pairs |
| repeated_bigram_rate | Repeated bigram occurrences divided by all bigram occurrences |

Empty continuation ratios are defined as zero.
