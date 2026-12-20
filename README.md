# Nisba API

**Which ads really bring orders?** Every ad platform claims the same sale. Nisba (نسبة, Arabic for
"share" and "ratio") records the visits of a shop, connects the devices of each customer, splits every
order's revenue over the visits before it, and shows the return of every channel while it happens.
Where clicks cannot give the answer, it runs an experiment and corrects itself.

This repository is the backend: Python, FastAPI, PostgreSQL, NumPy.
Web app (Next.js): **[Multi-Touch-Attribution-MTA-Real-Time-ROAS-Engine-fe](https://github.com/vaseem148/Multi-Touch-Attribution-MTA-Real-Time-ROAS-Engine-fe)**

> The demo shop "Sidra & Salt" (سدرة وملح, bath and home fragrance) is simulated. That is the point: in a
> simulated market the true effect of every channel is known, so every model can be graded. A real shop
> never gets to see that.

## Contents

[What it does](#what-it-does) · [The result in numbers](#the-result-in-numbers) · [Architecture](#architecture) ·
[Quick start](#quick-start) · [Credit](#how-credit-is-split) · [Experiments](#geo-experiments) ·
[Budgets](#the-budget-planner) · [Late orders](#late-orders) · [People](#connecting-devices-and-protecting-people) ·
[Own shop](#connect-a-real-shop) · [The simulator](#the-simulated-market) · [Tests](#tests) · [Deploy](#deploy) ·
[Limits](#limits)

## What it does

- **Collects** visits with a small script, orders and refunds from the shop's server (signed requests), and ad
  spend from the Meta Marketing API or CSV files of any platform.
- **Connects** visits on phone and laptop to one person through hashed emails and phone numbers.
- **Splits credit** with eight models over the same journeys. Markov chains and Shapley values are trained on
  the shop's own data. Money is split to the last fils: the parts always add up to the order.
- **Measures** with geo experiments: switch a channel off in some regions, compare with the others, and
  multiply the channel's credit by what was found. This is the ninth, *calibrated* model.
- **Plans budgets** with a response curve per channel, and lets the experiments judge the plan instead of the
  model that made it.
- **Runs live**: orders and visits reach the dashboard through a WebSocket within about a second.
- **Warns** about falling ROAS, spend spikes, tracking gaps, bot clicks and campaigns without tags.
- **Answers questions** in English and Arabic. Claude, if it is configured, only chooses the report; all numbers
  come from the database.

## The result in numbers

`uv run python scripts/evaluate.py` builds simulated shops and compares every model with the truth. For the demo
shop (24 weeks, 60,000 people, 16,700 orders):

| Model | Revenue given to the right channel | Its budget plan promises | and really brings |
| --- | ---: | ---: | ---: |
| First touch | 58.8% | +2,172 AED a day | −1,166 |
| Last touch | 60.3% | +2,903 | −1,698 |
| Last non-direct | 63.1% | +3,221 | −1,699 |
| Linear | 63.0% | +2,727 | −1,699 |
| Position based | 63.2% | +2,701 | −1,699 |
| Time decay | 63.1% | +3,078 | −1,699 |
| Markov chain | 59.3% | +3,487 | −1,699 |
| Shapley value | 62.6% | +3,231 | −1,671 |
| **Calibrated by experiments** | **73.4%** | +1,940 | **+341** |

"Really brings" is measured by living through the next 28 days twice with the same random numbers, once with the
old budgets and once with the plan.

Three things stand out:

1. The eight click models agree with each other and are wrong together. Nobody clicks on a video ad and buys at once,
   so all of them give TikTok almost nothing, and all of them praise the ad on the shop's own name, which only catches
   people who were on their way to the shop anyway.
2. A better formula does not help. Shapley values are no more accurate here than simple rules, because the information is
   missing from the clicks.
3. An experiment does help:

| Experiment | Measured ROAS (90% interval) | Truth | Click model | The platform's claim |
| --- | ---: | ---: | ---: | ---: |
| Ads on the shop's own name | −0.13 (−6.87 to 6.61) | 0.00 | 5.74 | 11.59 |
| TikTok | 2.79 (1.25 to 4.34) | 3.05 | 0.20 | 3.88 |
| Meta prospecting | 2.17 (1.01 to 3.33) | 2.24 | 0.70 | 2.78 |

The simulator and the models share an author, so read the order, not the decimals. Other random numbers give other
results; `scripts/evaluate.py --shops 5` shows how much they move.

## Architecture

```mermaid
flowchart LR
  subgraph shop [The shop]
    JS["t.js<br/>visits, consent"]
    SRV["Shop server<br/>orders, refunds (HMAC)"]
  end
  subgraph ads [Ad spend]
    META["Meta Marketing API"]
    CSV["CSV of any platform"]
  end
  SIM["Simulated market"]
  JS --> INBOX[("events<br/>(inbox)")]
  SRV --> INBOX
  SIM --> PIPE
  INBOX --> PIPE["Pipeline<br/>merge, identify, classify, credit"]
  META --> STATS[("ad_stats")]
  CSV --> STATS
  PIPE --> ORDERS[("orders, touchpoints,<br/>order_touches, rollups")]
  ORDERS --> TRAIN["Training<br/>Markov, Shapley"]
  TRAIN --> ORDERS
  ORDERS --> REPORTS["Reports, forecast,<br/>experiments, budgets"]
  STATS --> REPORTS
  REPORTS --> API["FastAPI"]
  PIPE -- "NOTIFY" --> HUB["WebSocket hub"]
  HUB --> WEB["Web app"]
  API --> WEB
```

| Concern | Choice |
| --- | --- |
| API | FastAPI, Pydantic v2, Python 3.12, [uv](https://docs.astral.sh/uv/) |
| Database | PostgreSQL 16, SQLAlchemy 2 (async) with asyncpg, Alembic; embedded through `pgserver` in development |
| Jobs | A queue in Postgres (`FOR UPDATE SKIP LOCKED`, leases, retries); no Redis |
| Realtime | WebSocket, fanned out with `LISTEN/NOTIFY`; an event of a rolled back transaction is never sent |
| Maths | NumPy only: Markov chains, Shapley values, logistic regression, Poisson regression, synthetic control, Student's t |
| AI | Anthropic SDK with structured output; a deterministic fallback that says so |
| Auth | Argon2id, 15 minute access tokens, rotating refresh cookie, single-use WebSocket tickets, three roles |
| Operations | structlog with request ids, Prometheus at `/metrics`, `/api/health` |
| Quality | pytest, Hypothesis, mypy strict, ruff |

```
app/
  core/        settings, database, jobs, realtime, security, errors
  engine/      pure maths, no database: credit, markov, shapley, geo, budget, maturity, decompose, detect
  pipeline/    events -> visits, people, orders, credit; training
  modules/     HTTP: auth, workspaces, tracking, analytics, experiments, budget, spend, alerts, ask, demo, realtime
  sim/ seed/   the simulated market and its history
scripts/       seed.py, evaluate.py
tests/
```

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and nothing else. PostgreSQL comes as a Python package.

```bash
uv sync
uv run python -m app
```

The first start builds the demo shop in the background (about three minutes; `/api/health` shows the progress).
Docs: http://localhost:4008/api/docs. Logins: `owner@nisba.demo`, `analyst@nisba.demo`, `viewer@nisba.demo`, password
`Demo@123`. `.env.example` explains every setting.

```bash
uv run pytest                                  # everything
uv run ruff check . && uv run mypy app tests scripts
uv run python scripts/seed.py --reset          # a fresh demo shop
uv run python scripts/evaluate.py --shops 2    # models against the truth
```

## How credit is split

A journey is the list of a person's visits in the 30 days before an order. Eight models share the order among them:

| Model | Rule |
| --- | --- |
| First, last, last non-direct touch | One visit takes everything |
| Linear, position (40/20/40), time decay (half-life 7 days) | Fixed formulas |
| Markov chain | How many orders would be lost if a channel disappeared from all journeys? |
| Shapley value | The average extra chance of an order that a channel adds, over all orders of arrival |

The last two are trained on journeys with and without an order, once a day (in the demo every Monday). The order's revenue is then split in whole fils
with the largest remainder method, so a report never loses or invents money. Refunds take credit back.

Reports can count revenue on the day of the order, or on the day of the visit that earned it. The second way is the fair one
for ROAS, because that is when the money was spent.

## Geo experiments

`POST /api/workspaces/{id}/experiments/plan` proposes groups of regions that the other regions predict well, with the
smallest effect that a test could find and its price. During the test the channel is paused there.

- **Forecast**: a synthetic control, the mix of untouched regions that followed the test regions most closely on ordinary days,
  before and after the test.
- **Is it real?** Every untouched region is analysed as if it had lost its ads. How far those move on their own decides how
  large a gap must be. The first version used conformal permutation over time; in simulated markets its "90%" intervals held the
  truth only 54 to 69% of the time, because regions drift slowly. The present one held it in 87 to 97% of the runs over 27
  settings (92% on average). A test keeps that promise.
- **Calibration**: Bayes' rule combines the measured ROAS with a wide, heavy-tailed prior around the click model. A precise test
  decides, a vague one hardly moves the credit, and a test that found out nothing leaves every dirham where it was.

## The budget planner

Revenue per channel is fitted as `a × spend^b` with Poisson regression on daily data and a prior on `b`. The best split gives every
channel the same *marginal* return. Two numbers are shown for each plan: what the model that made it expects, and what the
experiments expect, with an 80% range. In the demo shop a plan can be lived through for 28 days before anybody uses it.

## Late orders

People buy days after the click, so yesterday's ROAS always looks bad. Nisba learns from older days which share of the revenue had
arrived after how many days (chain ladder, a method from insurance) and shows today's value next to the expected final one, with a
range and a backtest against doing nothing.

## Connecting devices and protecting people

- Emails, phone numbers, customer numbers and cookies are turned into keyed hashes before anything is stored. Each shop has its own
  key, encrypted at rest. The inbox never contains the plain values.
- Signing in on a second device connects both. On a shared tablet a visit belongs to whoever signs in within an hour after its
  start, otherwise to the last person who signed in before it.
- No consent, no identification: orders still count, but without a journey.
- `POST /api/workspaces/{id}/privacy/erase` forgets a person. The money in the reports stays.
- Events may arrive twice, late, in any order and in any batch. The result is the same; a property test checks this with random
  event streams.

## Connect a real shop

```html
<script async src="https://YOUR-API/api/t.js" data-key="nb_pub_..."></script>
```

```python
import hashlib, hmac, json, time, httpx

body = json.dumps(
    {
        "orders": [
            {
                "id": "1001",
                "placedAt": "2026-12-20T10:00:00+04:00",
                "total": "249.00",
                "currency": "AED",
                "email": "buyer@example.com",
                "deviceId": cookie_value,
                "region": "dubai",
            }
        ]
    }
).encode()
stamp = str(int(time.time()))
signature = hmac.new(SECRET.encode(), stamp.encode() + b"." + body, hashlib.sha256).hexdigest()
httpx.post(
    "https://YOUR-API/api/s2s/orders",
    content=body,
    headers={
        "X-Nisba-Key": KEY_ID,
        "X-Nisba-Timestamp": stamp,
        "X-Nisba-Signature": f"sha256={signature}",
    },
)
```

Keys are made in Settings. Spend comes from a Meta ad account (`ads_read`) or from CSV files; the import recognises the columns
of the usual exports and reports every line that it cannot read.

## The simulated market

60,000 people in 17 Gulf regions see ads, remember and forget them, search, click, change devices, buy, buy again and return goods.
Ads raise the wish to buy even without a click. Some people would have bought anyway, and retargeting and brand ads mostly reach those.
Platforms claim orders by their own generous rules. The truth per channel comes from running the same market, with the same random
numbers, without that channel.

Planted accidents show the alerts: a typing mistake in a budget, a campaign without tags, six hours without tracking, bot clicks.

## Tests

`uv run pytest` starts its own PostgreSQL. Besides the usual cases:

- random event streams in random batches and orders must give the same journeys, credit and totals (Hypothesis)
- every endpoint answers 401 without a login and 404 to members of other shops
- the 90% intervals of experiments are counted over 240 simulated tests
- money: credit adds up to the fils for every order and every model, also after refunds, new budgets and skipped days
- hostile tracking input gives 4xx, never 500; CSV exports are safe to open in Excel
- Claude is replaced by a fake in all tests. Refusals, timeouts and missing credentials end in the rules

## Deploy

Render (free web service) and [Neon](https://neon.tech) (free PostgreSQL); `render.yaml` holds the settings.

1. Create a Neon project in Frankfurt and copy the **direct** (not pooled) connection string.
2. Make a key: `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`
3. Fill the database from your own machine, with the connection string and the key of production:
   `DATABASE_URL=... SECRETS_KEY=... uv run python scripts/seed.py`
4. Create the Render blueprint from this repository and enter `DATABASE_URL`, `SECRETS_KEY` and `WEB_ORIGIN`.
5. Deploy the web app to Vercel with `API_URL` set to the Render address.

The demo database needs about 225 MB, which fits Neon's free plan. Its clock stops after 280 simulated days for that reason.

## Limits

- Spend is read directly from Meta only. Google, TikTok and Snapchat data come through CSV files.
- Budgets are written to the demo market only. In a real shop the plan is a recommendation.
- An experiment needs a shop that sells in several regions and has enough orders. With about 95 orders a day, only large effects can be
  proven; the brand search test above could not rule out the click model.
- Channels that were never tested keep the credit of the click model. The calibrated model is only as good as the tests behind it.
- Response curves are learned from small daily changes. Without any variation in the budgets they are mostly prior.
- Rules for channels apply to new visits, not to old ones.
- Alerts appear in the app. There is no email or Slack delivery.
- Rate limits are kept per process.

## License

MIT
