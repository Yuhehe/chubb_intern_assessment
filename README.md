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
| `compare` | Compares prices, and counts the bind rate in seven ways | `comparison.json`, `review_list.csv` |
| `clients` | Compares what the same client accepted and declined | `clients.json`, `client_matches.csv` |
| `insights` | Writes the conclusions | `insights.json` |
| `report` | Builds the web page | `report.html` |

`output/llm_usage.jsonl` records the tokens and cost of every call.

## How it works

1. **Read.** Documents with text go to the model as text, scans as pictures. Claude Haiku 5.5 copies
   each value exactly as printed and picks one of our five product lines.
2. **Check.** Code looks for every copied value in the document itself (for scans, in the text found
   by RapidOCR on this computer), checks required fields, and adds up the premiums. If a check fails,
   Claude Opus 5.5 reads the document again. If it still fails, the line is listed for a person.
3. **Compare.** The benchmark is what competitors charge for the same country, product and industry,
   before tax. See [The price benchmark](#the-price-benchmark).
4. **Match clients.** Names are compared without case, punctuation and forms such as "Company" and
   "Co.". Then the quotes one client accepted are compared with those it let lapse, for the same
   product.
5. **Conclude.** Claude Opus 5.5 receives the figures and writes the conclusions. It writes the id of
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

## The price benchmark

There are only 410 competitor lines, too few for a median per country, product and industry. So the
benchmark is a level per country and product, times a factor per industry:

1. Divide each competitor premium by the factor of its industry. All factors start at 1.
2. Take the median per country and product. This is the level.
3. Divide each premium by its level and take the median per industry. This is the new factor.
4. Repeat until no factor moves by more than 0.1%, at most ten times.

This is a standard method called median polish. An earlier version took the plain median first and
applied the factor once. That was biased: 57% of the Hong Kong competitor lines are from low-price
industries, against 47% of our own, so the Hong Kong benchmark was about 4% too low. Hong Kong looked
5.0% dearer than competitors; it is 0.7%.

Every run tests the benchmark on competitor premiums:

| Test | Typical error |
|---|---|
| Documents left out in turn, so the benchmark has not seen them | 7.0% |
| Documents it has seen. Much lower would mean that it only fits this sample | 6.4% |
| Left out, without the industry factor | 13.8% |
| Left out, with the industries shuffled. As bad as no factor, so the factors are not chance | 14.3% |

The method needs a mix of industries in each group. In a simulation with 85% of one country's lines
from low-price industries and 15% of the other's, it was about 4% off (the plain median: 26%). With a
stronger split it fails. In the current documents, no industry has more than 42% of the lines for a
country and product.

## What the competitor documents are

There is no column that says who won. But the documents are not all the same:

| Documents | Number | What they show |
|---|---|---|
| Policy schedules and renewal notices | 154 | A policy number, a period of insurance and a tax invoice. The client seems to have bought this cover, so the premium is a price that was accepted |
| Single quotes and broker comparisons | 46 | An offer. The outcome is unknown |

An issued policy does not mean that our quote was lost. Our bind rate for these clients, on the same
product at about the same time, is 36.6%, close to our usual 38.2%. For 271 of the 350 policy lines,
a client of that name also bound the same product with us for an overlapping period. So the documents
serve as a price reference, not as a list of lost quotes.

## What clients accept

Two quotes to the same client for the same product, one accepted and one lapsed. 50% means that it
made no difference:

| The accepted quote was the one with | How often |
|---|---|
| Lower price | 61.5% |
| Lower price, among quotes with the same limit | 61.4% |
| Website, not mobile app | 57.3% |
| Broker, not online | 55.0% |
| Higher limit, lower deductible, instalments, a discount scheme, renewal | 49% to 51%, no clear difference |

Price matters most to medium clients (67.9%) and least to micro clients (54.4%). With the outcomes
shuffled, every row comes out near 50%, and a test checks this.

## Ways to count the bind rate

One quote holds one to five coverage lines, each with its own status, and 38% of the lines are still
open. We use the first row, because a client can accept one line and leave another, and because a
price belongs to a line.

| What is counted | Bound | Out of | Rate | When we are 10% cheaper | When we are 10% dearer |
|---|---|---|---|---|---|
| Coverage lines, all | 12,992 | 34,010 | 38.2% | 45.1% | 20.7% |
| Coverage lines, bound or lapsed only | 12,992 | 21,042 | 61.7% | 70.3% | 37.5% |
| Coverage lines, expired ones count as lost | 12,992 | 31,936 | 40.7% | 47.9% | 22.4% |
| Quotes with at least one line bound | 9,188 | 15,496 | 59.3% | 63.5% | 38.4% |
| The same, without quotes that have an open line | 4,458 | 6,132 | 72.7% | 79.2% | 46.7% |
| Quotes with every line bound | 2,872 | 15,496 | 18.5% | 24.3% | 11.2% |
| Premium, before tax | | | AU 35.8%, HK 34.8%, MY 37.5% | | |

The level changes, the conclusion does not: in every row, dearer quotes bind less often.

## Assumptions and limits

- The figures show that dearer quotes bind less often. They do not prove that price is the cause.
- We only know our own bind rate. The documents do not show how often competitors win.
- "The same client" means the same name, country and industry. Industry and size agree on 99% of the
  names, but the registration number differs on almost every quote and the city often does. So one
  name may cover several companies, and a competitor document cannot be tied to one of our quotes.
  The results describe clients as a group.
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
- Flag dear prices on a random half of new quotes and compare their bind rate with the other half.
- Use separate steps to locate and classify products if new layouts cause errors.

## Development

```bash
uv run pytest
```

Tests use a local stand-in for the API, so they are free and need no key.
