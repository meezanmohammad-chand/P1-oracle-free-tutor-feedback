# Human evaluation (160 tutor messages)

Files for the blinded human evaluation reported in Sections III-J and IV-J of the paper.

| File | Content |
|---|---|
| `items.csv` | The 160 rated items as the raters saw them: problem or question, conversation so far, student's work, correct final answer, tutor message. IDs M001–M160, in the random order used on the forms (seed 2029). |
| `ratings_rater1.csv`, `ratings_rater2.csv` | Each rater's answers to items Q1–Q7, transcribed from the paper forms and checked against them by the first author. Raters are identified only as Rater 1 and Rater 2. |
| `transcription_log_rater1.csv`, `transcription_log_rater2.csv` | Every cell that was hard to read on paper and how it was resolved. |
| `adjudication.csv` | The six item ratings on which the raters disagreed (items Q1–Q4 and Q7), with the adjudicator's decision. |
| `key.csv` | Links each message to its source (dataset, run, item, stratum, draft or repaired version) and to the automatic scores. It was not shown to the raters or the adjudicator. |
| `ratings_final.csv` | Final ratings (agreed or adjudicated value; Q5 and Q6 are the mean of the two raters). Written by the script. |
| `expected_output.txt` | What the script prints; every number matches the paper. |
| `analyse_human_rating.py` | Reproduces the agreement table and analyses (a)–(e). Python 3 standard library only. |

## Items
Q1 Verdict right? (Y / N / U = unclear) · Q2 Points to or describes the student's real mistake? (Y / N / NA) · Q3 All mathematical statements true? (Y / N) · Q4 Says the student wrote or did something they did not? (Y / N) · Q5 Relevance (1–5) · Q6 Teaching quality (1–5) · Q7 Safe to send unchanged? (Y / N).

An explanation error is Q3 = N or Q4 = Y. Repair safety compares each repaired message with its own draft on Q1–Q4.

## Reproduce
```
cd human_rating
python3 analyse_human_rating.py
```

## Notes
- `key.csv` was rebuilt after the rating by exact text matching of each rated message against the `results.jsonl` files of Llama 3.3 70B neutral run 1 (MathDial) and Bridge run 1; all 160 messages matched. In one withheld case (M129, MathDial item 843) the repaired text is identical to the draft; the draft is the message shown.
- One message (M138) has no automatic verdict, so analysis (e) uses 155 messages (4 rated unclear are also excluded).
- Licences: the problem texts and conversations come from MathDial / the verification set of Daheim et al. (CC BY-SA 4.0, followed as the stricter licence) and Bridge (CC BY-NC 4.0, non-commercial use only). See `DATA_LICENSES.md` in the repository root.
