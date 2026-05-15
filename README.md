# SRL-Guided Dialogue Summarisation (SAMSum)

This repository implements a **Semantic Role Labelling (SRL) guided summarisation pipeline** for the SAMSum dataset.

## Overview

We build upon the PromptSum methodology (Ravaut et al., 2023), which uses discrete entity chains to guide a summarisation model. However, for dialogue, entity chains are often too coarse—they capture *who* and *what*, but drop the relational structure of "who did what to whom." 

This pipeline replaces flat entity chains with **Semantic Role Labelling (SRL)** triples. For each SAMSum dialogue we extract speaker-aware Subject-Verb-Object triples with spaCy and prepend them to the dialogue. 

The encoder sees:
```
SRL:
Amanda baked cookies
Amanda bring you
Hannah needs number
...

DIALOGUE:
Amanda: I baked cookies. Do you want some?
Jerry: Sure!
...
```

## The trick that matters

We parse each dialogue line *separately* and substitute first-person pronouns with the speaker's name. So `"I baked cookies"` said by Amanda becomes the triple `"Amanda baked cookies"`, not `"I baked cookies"`. 

Without that step the SRL output is full of `"I X"` triples that don't tell the model anything new. With it, every triple is grounded to a named participant, which is exactly what summaries refer to. This is the key advantage SRL has over plain entity chains: entity chains say *Amanda is in this conversation*, SRL says *Amanda is the one who baked the cookies*.

## Results

On the SAMSum dataset, this SRL-guided approach significantly outperforms the unguided baseline and the original PromptSum entity-chain formulation.

| Metric  | Score | vs. PromptSum Entity Chain |
| ------- | ----- | -------------------------- |
| ROUGE-1 | 53.70 | +3.88                      |
| ROUGE-2 | 28.33 | +3.44                      |
| ROUGE-L | 45.65 | +4.60                      |

### Per-epoch validation
| Epoch | Train loss | Val loss | R-1   | R-2   | R-L   |
| ----- | ---------- | -------- | ----- | ----- | ----- |
| 1     | 13.46      | 1.522    | 50.23 | 25.88 | 41.90 |
| 2     | 12.39      | 1.485    | 50.54 | 26.24 | 42.39 |
| 3     | 11.97      | 1.479    | 50.85 | 26.39 | 42.60 |

*(Test ROUGE is from the best checkpoint (epoch 3) on 100 held-out test samples.)*

## Known limitations / Failure modes
- Dialogues with a lot of small-talk filler ("haha", "lol", "yeah") produce very few triples — the structure block degrades to `participants: A, B`.
- Heavy use of "we" stays unresolved (we only resolve "I/me/my", not "we/us/our") — adding a pass for plural pronouns is the obvious next change.
- The triple ordering reflects parse order, not narrative importance. A learned saliency reranker on top would probably help.

## Project Structure

```text
.
├── train.py           # Main training and evaluation script
├── data/
│   ├── config.py      # Hyperparameters and model configuration
│   └── utils.py       # Shared scaffolding (tokenization, dataset, ROUGE metric)
└── README.md          # This file
```

## Setup & Requirements

**Dependencies:**
```bash
pip install torch transformers datasets evaluate spacy numpy nltk
```

**spaCy Model:**
The training script uses the `en_core_web_sm` model for dependency parsing to extract SVO triples. The script will attempt to download it automatically, but you can also install it manually:
```bash
python -m spacy download en_core_web_sm
```

## Running the Pipeline

To train the model and evaluate it on the test set, simply run:
```bash
python train.py
```

*Note: The model is fine-tuned end-to-end using the PEGASUS-XSum backbone. A single Kaggle T4 GPU (16 GB) takes approximately 4 hours for 3 epochs.*
