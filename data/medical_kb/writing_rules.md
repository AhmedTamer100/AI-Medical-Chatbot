# Medical KB writing rules

The entries in `conditions.jsonl` are generated with AI and validated by `scripts/validate_kb.py` (no runtime LLM involved). Each entry covers one topic from `topics.yaml` in English and in Modern Standard Arabic. The chatbot quotes these entries in its answers, so accuracy and safety matter more than detail. The hospital name is never written into entries; the app injects it from the dataset.

## Content
- General, patient-friendly information only, for an adult with no medical training.
- `summary`: two or three sentences describing the topic.
- `possible_causes`: each phrased as a possibility ("may be caused by…", "قد يكون سببه…"). Never a diagnosis stated as fact.
- `self_care`: only safe general measures (rest, fluids, sleep, diet, heat/cold packs, avoiding triggers, monitoring). **No prescription drugs, no medicine names, no doses, no quantities of tablets.** "Ask a pharmacist or doctor before taking any medicine" is allowed.
- `red_flags`: concrete warning signs that need urgent care (e.g. "sudden weakness on one side of the body"). At least two.
- `when_to_see_doctor`: one or two sentences on when to book a visit.
- `specialty_ids`: a subset of the topic's IDs in `topics.yaml`.
- `urgency`: routine | soon | emergency — the topic's `urgency_hint` unless clearly wrong.

## Language
- `en`: clear, plain English; no Arabic text.
- `ar`: the same content in **Modern Standard Arabic (الفصحى)**, simple and warm. No dialect words (never: عايز، إزاي، دلوقتي، كده، مش، عشان، أبغى، وش، شلون، شو، كتير — full list in `data/lexicons/dialect_markers.json`). Western digits (0-9).
- The Arabic is a faithful equivalent of the English, not a word-for-word translation.

## Format
- Each list (`symptoms`, `possible_causes`, `self_care`, `red_flags`) has 2–6 items; each item one short sentence or phrase (under 25 words).
- About 300–350 words per language in total (validator range: EN 180–520, AR 140–520).
- No markdown, bullet characters or headings inside strings.

## Fixed fields
- `review_status`: `draft` until the user approves it with `scripts/review_kb.py --approve`.
- `source_note`: `AI-generated synthetic content for the DMS assessment`.
