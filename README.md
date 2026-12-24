# CompeteSignal

CompeteSignal reads the competitor quotes that brokers upload, compares them with our own quotes, and
says which price to aim for against competitors and which open quotes to re-price first, to improve
our quote-to-bind rate.

A language model reads the documents and writes the conclusions. Every figure is calculated by code.
Given a new batch of documents, the same command produces new conclusions without a code change.

The original task is in [docs/assignment.md](docs/assignment.md).

## Set up and run

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the packages itself.

```bash
uv sync
```

```bash
uv run competesignal run
```

Then open `output/report.html`. It works without a network connection.

All the data is in the repository: our workbook, `business_package_quote_master_data.xlsx`, and the
200 competitor documents in `competitor_docs/`. **The models' answers from our last run are there too,
in `.cache/llm`.** So this run needs no API key, costs nothing and takes a minute or two. It works out
every figure again from the data, but it does not call the models: it uses the answers they gave
before, for the values read from the documents and for the findings.

### Let the models answer again

1. Create the settings file for your Anthropic API key, then open `.env` and fill in
   `ANTHROPIC_API_KEY`:

   ```bash
   cp .env.example .env
   ```

2. Check the connection. This reads two documents and costs well under one cent:

   ```bash
   uv run competesignal check-llm
   ```

3. Delete the folder `.cache/llm` and run again. `git restore .cache` brings the saved answers back.

This reads all 200 documents and writes new findings. It costs $0.80 to $1.20, depending on how often
the findings are written again, and takes about five minutes, mostly because of the API's rate limit.
Expect the same figures and the same message in other words. A new document, or a change to the
workbook, the prompts or the models, also asks the models again, but only for what changed.

To try it on a few documents, add `--sample 40`. This needs a key, as other figures need new findings.
With too few documents, most groups have no benchmark; the page says so.

Each step can also run alone, in this order:

| Command | What it does | Writes to `output/` |
|---|---|---|
| `baseline` | Our own bind rate by product and country | `baseline_*.csv` |
| `extract` | Reads the documents | `extractions.jsonl`, `reading.json` |
| `normalize` | Turns text into numbers and dates, and lists what needs a person | `competitor_lines.csv` |
| `compare` | Compares prices, and counts the bind rate in seven ways | `comparison.json`, `review_list.csv` |
| `clients` | Compares what the same client accepted and declined | `clients.json`, `client_matches.csv` |
| `pricing` | Works out which prices against competitors give close to the best profit | `pricing.json`, `price_advice.csv` |
| `factors` | Tests every field of our workbook for a link with acceptance | `factors.json` |
| `insights` | Writes the conclusions and checks them against the figures | `insights.json` |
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
5. **Suggest a price.** Code works out which prices against the competitor benchmark give close to the
   best profit, and a lower premium for open quotes above them. See
   [Which price to aim for](#which-price-to-aim-for).
6. **Test every field.** A model looks for anything else in our workbook that goes with acceptance.
   See [What else matters](#what-else-matters).
7. **Conclude.** Claude Opus 5.5 gets the figures, each with an id, and writes the findings. It writes
   the id and code fills in the number. An answer with a typed number or an unknown id is rejected.
8. **Check the conclusions.** A second call compares every statement with the figures. If one is
   wrong, the findings are written again, at most twice. What is still wrong then is shown on the
   page for a person.

Settings such as the models, price bands and minimum group sizes are in [config.toml](config.toml).
Models are called through LiteLLM, so another provider needs a different model name and key.

The code follows the same steps:

| Folder in `src/competesignal/` | What is in it |
|---|---|
| `definitions/` | Product lines, industries and the fields of a competitor line |
| `reading/` | Open a document, ask the model, check the answer |
| `tables/` | Our workbook and the competitor lines as clean tables |
| `analysis/` | The price benchmark, bind rates, client choices and target price |
| `reporting/` | The conclusions and the web page |

`cli.py` holds the commands, `pipeline.py` the steps, `llm.py` the model calls and `config.py` the
settings. The tests use the same folders.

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
| Left out, with the industries shuffled among the documents, 40 times | typically 14.2% |

None of the 40 shuffles does as well as the real industries, so the factors are not chance. The page
works this verdict out on every run, and says the opposite if the data do.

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

## Which price to aim for

The yardstick is the competitor benchmark, before tax on both sides. Bound and lapsed lines only:

| Our price against competitors | Bind rate |
|---|---|
| More than 10% cheaper, however far | 70% to 71% |
| 5% to 10% cheaper | 67.3% |
| 0% to 5% cheaper | 63.1% |
| 0% to 5% dearer | 59.2% |
| 5% to 10% dearer | 51.6% |
| 10% to 15% dearer | 43.5% |
| 15% to 20% dearer | 40.9% |
| 20% to 30% dearer | 29.0% |
| More than 30% dearer | 12.7% |

Profit per quote is the chance that the client accepts, times the premium left after costs. Past
claims (30.2% of premium) and commission (5.1%) are in the workbook. Other costs are not, so a price
has to be good whether they are 0%, 15% or 30%. The program finds:

- **the target**, the price that stays closest to the best profit in all three cases: 2% dearer than
  competitors (95% range: 2% cheaper to 8% dearer);
- **the range that needs no change**, where the profit is at least 95% of the best in all three cases:
  from 1% cheaper than competitors to 5% dearer. The top of this range is not exact: its 95% range is
  1% to 13% dearer. 281 of the 549 lines to re-price are less than 13% dearer, so the case for a cut
  is weaker there. The list marks them with `close_call`. The other 268 come first.

| Our price now | Smallest change | To the target | Bind rate, now and at the target | Valid open lines |
|---|---|---|---|---|
| More than 1% cheaper, new quotes only | +12.6% | +16.0% | 68% to 60% | |
| 5% to 10% dearer | -2.0% | -4.8% | 51% to 60% | 194 |
| 10% to 15% dearer | -6.4% | -9.1% | 44% to 60% | 134 |
| 15% to 20% dearer | -10.4% | -12.9% | 40% to 60% | 94 |
| 20% to 30% dearer | -14.8% | -17.3% | 28% to 60% | 93 |
| 30% to 60% dearer | -21.8% | -24.0% | 14% to 60% | 34 |

The first row costs bind rate and gains profit, so it needs a test first. The other rows gain both.

The 95% ranges come from drawing the clients, each with all of its quotes, and the competitor
documents again, 1,000 times. They are wide because the benchmark rests on 410 competitor lines.

As a cross-check, the list also shows our own usual premium: the median of our quotes for the same
country, product and industry. 547 of the 549 lines are above that too. It does not decide anything.

## What else matters

Nobody picks the fields. The program takes every column of the three sheets that is known before the
client decides, 70 in all, including limit, deductible, type of excess, past claims and everything on
buildings and natural hazards. A logistic regression starts with price, country, product and
industry. The field that adds most is taken in and the rest are tested again, until none adds more
than chance would.

| Linked with | Field | Highest | Lowest |
|---|---|---|---|
| Acceptance, at the same price | Channel | Broker 69.2% | Mobile app 54.8% |
| Our premium | Client size | Medium, 7.0% above average | Micro, 5.6% below |
| Our premium | Channel | Broker, 5.0% above average | Website, 3.0% below |

Limit and deductible go with neither. In real insurance they should, so this says something about the
data, not about insurance.

The limit, the deductible and past claims still serve as a check on who gets a cut: the list of open
quotes shows them, and marks lines where the cut would not pay if the client's past claims repeat.

## Does it hold for other clients?

A result that only fits the clients it was worked out on is of no use. So every run splits the clients
into five groups, leaves out one at a time, works everything out again on the other four, and tries the
result on the group left out. All quotes of a client stay in the same group. Otherwise the same client
would be on both sides, and the result would look better than it is.

| Group left out | Target | No change needed | Profit for that group, share of its best |
|---|---|---|---|
| 1 | +5% | 0% to +8% | 97.0% |
| 2 | +2% | 0% to +4% | 99.4% |
| 3 | +3% | -2% to +7% | 95.5% |
| 4 | +1% | -3% to +5% | 92.0% |
| 5 | +3% | -1% to +7% | 91.1% |

All prices are against competitors. The competitor documents of the clients left out are left out too.
The best price of a group is itself picked on a fifth of the clients, so part of the gap is chance.

The program also works out the target on one country alone, and tries the target for all there:

| Country | Its own target | Profit there at +2%, share of its best |
|---|---|---|
| Australia | -3% | 94.8% |
| Hong Kong | +4% | 98.0% |
| Malaysia | +2% | 99.7% |

One target is good enough for Hong Kong and Malaysia. In Australia it is just below the 95% that counts
as close to the best, so go gently there. The open question on tax, under
[Assumptions and limits](#assumptions-and-limits), may play a part.

The field search runs in the same way. All five runs find the channel and nothing else. The models are
scored by how often they rank an accepted line above a lapsed one (50% is guessing):

| Model | Clients it learned from | Clients left out |
|---|---|---|
| Price, country, product and industry | 63.8% | 63.5% |
| With the channel | 66.0% | 65.7% |
| Boosted trees with every field | 68.8% | 65.3% |

The regression does as well on new clients as on old ones, so it is not overfitted. The trees are, a
little, and still find nothing that the short list misses. On 500 made-up outcomes in which only price,
country, product and industry count, the search named a field in 0.6% of cases.

This does not show what causes a client to accept, or whether the pattern lasts: the split is by
client, not by date. With 66%, the model is of use for patterns, not for a single quote.

## Do the conclusions follow the data?

The brief asks for a solution powered by a model, not for the output of a coding assistant. So the
prompts explain the terms and how to word things honestly, but not what the figures show, and the
text on the page is filled in from the results. To test this, the clients' decisions are replaced
with made-up ones, so that the right answer is known and differs from the real one:

```bash
uv run python evaluation/check_conclusions.py
```

| Made-up pattern | What the system must say | Result |
|---|---|---|
| Every step down in price wins clients. A low deductible and one type of excess matter too | A lower price always wins, also far below competitors; low deductible wins; "Annual Aggregate" wins | All three said |
| Price makes no difference, only client size does | No clear link with price; no reason to cut; medium clients accept most | All three said |

A run costs $1.10 to $1.70. The first version of the prompt failed this test: a finding had been written
into it, and the system repeated it although the made-up data showed the opposite. With the finding
taken out, the system reaches it by itself on the real data and drops it on the made-up data.

The next run got five of the six facts. In the second pattern, one chance result (47.2% against 50%)
was read as a clear difference. About thirty such shares are looked at, so a few pass a 95% test by
chance. A share now counts as clear only when it is more than three standard errors from 50%, and the
model no longer gets the figures of the small groups, which halved the list. Then all six were said,
and again in every later run, also after the target price moved to the competitor benchmark. The
change was made after seeing the miss, so this shows that the system follows the data, not how often
it errs.

In the last real run, four statements were corrected on the way. For example, the model advised to send
quotes through brokers, although a link with the channel does not show that this would help. One
statement was still wrong in the third draft, the last one allowed: it says that website quotes bind
more "at the same price", and there is no such figure. The page shows it at the top for a person.

## What comes from the data, and what does not

- **Worked out from the data on every run:** every figure, table and list on the page.
- **Written by the model on every run:** the headline, findings, actions and limits.
- **Fixed text:** headings and explanations of terms. They hold no findings. The prompts hold no
  figures, and a test checks this.
- **Set by a person,** in `config.toml` or in the code: which comparisons to make, the questions that
  the findings should answer, the price bands, the 10% threshold of the review list, what counts as
  close to the best profit (95%), the assumptions on other costs, and the date on which a quote counts
  as expired (23 December 2026).
- **Written by hand from the results:** this README and the slides. They do not change by themselves.

Does another run give the same? We copied the code and the data to an empty folder, without the saved
answers, and ran everything again. All 395 figures and both lists of quotes came out the same. About
1.4% of the values read from the documents were copied in another form, such as `AUD 21,900` for
`21,900`, with no effect on any figure. The findings had other words and the same message. With the
saved answers in `.cache/llm`, the words are the same too. This was before the target price moved to
the competitor benchmark, which uses the same values from the documents.

New quotes and documents in the same form need no change. Another country, product or column name does.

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
- A second model call checks the conclusions. It finds many mistakes but not surely all, so a person
  should read them before they are used.
- Profit figures are estimates. They use past claims and commission from the workbook, and assumptions
  for other costs. Past claims may not repeat.
- Before tax we look 8.5% cheaper than competitors in Australia and 4.4% cheaper in Malaysia. These
  gaps are close to the sales tax there (10% and 6%). With our tax included, all three countries are
  about 1% dearer. One of the sources may record tax in another way than it says. This needs an
  answer from the owner of the data. It matters for the target price, which is before tax: if the
  Australian premiums are off by the tax, so is the gap of every Australian line on the list.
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
- Ask the owner of the data how tax is recorded, then decide if Australia needs its own target.
- Use separate steps to locate and classify products if new layouts cause errors.

## Development

```bash
uv run pytest
```

Tests use a local stand-in for the API, so they are free and need no key.
