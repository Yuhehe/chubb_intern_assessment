# CompeteSignal

CompeteSignal reads the competitor quotes that brokers upload, compares them with our own quotes,
and says which open quotes to look at first to improve our quote-to-bind rate.

A language model reads the documents and writes the conclusions. Every figure is calculated by code.
Given a new batch of documents, the same command produces new conclusions without a code change.

The original task is in [docs/assignment.md](docs/assignment.md).

## Set up

You need [uv](https://docs.astral.sh/uv/) and an Anthropic API key. uv installs Python 3.12 itself.

1. Install the packages:

   ```bash
   uv sync
   ```

2. Copy the `competitor_docs/` folder from the data pack into this folder. It is not in the
   repository. Our own workbook, `business_package_quote_master_data.xlsx`, is.

3. Create the settings file for your key, then open `.env` and fill in `ANTHROPIC_API_KEY`:

   ```bash
   cp .env.example .env
   ```

4. Check the connection. This reads two documents and costs well under one cent:

   ```bash
   uv run competesignal check-llm
   ```

## Run

```bash
uv run competesignal run
```

The first full run reads 200 documents. It costs about $0.40 and takes a few minutes, mostly because
of the API's rate limit. Answers are cached, so a repeat costs nothing unless something changed.

To try it on a few documents first, add `--sample 40`. With too few documents, most groups have no
benchmark; the page says so.

Then open `output/report.html`. It works without a network connection.

Each step can also run alone, in this order:

| Command | What it does | Writes to `output/` |
|---|---|---|
| `baseline` | Our own bind rate by product and country | `baseline_*.csv` |
| `extract` | Reads the documents | `extractions.jsonl`, `reading.json` |
| `normalize` | Turns text into numbers and dates, and lists what needs a person | `competitor_lines.csv` |
| `compare` | Compares prices and bind rates | `comparison.json`, `review_list.csv` |
| `insights` | Writes the conclusions | `insights.json` |
| `report` | Builds the web page | `report.html` |

`output/llm_usage.jsonl` records the tokens and cost of every call.

## How it works

1. **Read.** Documents with text go to the model as text, scans as pictures. Claude Haiku 5.5 copies
   each value exactly as printed and picks one of our five product lines.
2. **Check.** Code looks for every copied value in the document itself (for scans, in the text found
   by RapidOCR on this computer), checks required fields, and adds up the premiums. If a check fails,
   Claude Opus 5.5 reads the document again. If it still fails, the line is listed for a person.
3. **Compare.** The benchmark is the competitor median for the same country and product, times a
   factor for the client's industry. Both sides are before tax. Left out in turn, competitor premiums
   are predicted with a typical error of 7.5%; without the industry factor it is 13.8%.
4. **Conclude.** Claude Opus 5.5 receives the figures and writes the conclusions. It writes the id of
   a figure and code fills in the value. An answer with a typed number or an unknown id is rejected.

Settings such as the models, price bands and minimum group sizes are in [config.toml](config.toml).
Models are called through LiteLLM, so another provider needs a different model name and key.

## How well it reads

| Check | Result |
|---|---|
| 154 documents with several covers, against an independent reading by fixed patterns | 4,382 of 4,382 values equal |
| 29 scans, Haiku 5.5 reads the picture | 343 of 344 values right |
| 29 scans, Opus 5.5 reads the picture | 344 of 344, at 28 times the cost |
| 29 scans, OCR first, then Haiku 5.5 | 324 of 344 |

The one value Haiku missed was left empty, so the check caught it and Opus filled it in. The right
answers for the scans (`evaluation/scan_gold.json`) were typed in by an AI assistant looking at the
pictures and still need a spot check by a person.

To repeat the comparison (under $1):

```bash
uv run python evaluation/compare_models.py scans
```

## Assumptions and limits

- The figures show that dearer quotes bind less often. They do not prove that price is the cause.
- We only know our own bind rate. The documents do not say which competitor quotes were accepted.
- There is no claims or cost data, so the system cannot say whether a lower price is profitable.
- Competitor documents do not state the client's size. Larger clients pay us more, so some of their
  quotes may look dear for a good reason.
- 60 competitor premiums do not say whether tax is included. They are taken as before tax. Leaving
  them out does not change the conclusions.
- An open quote counts as valid or expired on the `as_of` date in `config.toml`.
- Some quotes in the workbook are dated after 22 December 2026. Leaving them out changes nothing.
- The data is fictional. Before using real client documents, check that they may be sent to an
  external provider.

## Next steps

- Have a person check the scan answers and a sample of the review list.
- Match competitor quotes to the same client in our own data, as a second view of the price gap.
- Try it: re-check half of the valid quotes on the list and compare their bind rate with the rest.
- Use separate steps to locate and classify products if new layouts cause errors.

## Development

```bash
uv run pytest
```

Tests use a local stand-in for the API, so they are free and need no key.
