# Draftcast — live win probability & Fearless draft assistant for League of Legends

Desktop app for coaching staff, written purely in Python. A **Draft simulator** with three modes —
**machine vs machine** (the engine drafts both teams and simulates the series), **manual** (you draft both teams)
and **semi-manual** (you draft your team, the engine counter-drafts and compares your choices with its own) — under
the current tournament draft rules and **Fearless** across Bo1/Bo3/Bo5 series, with **live win chances** for every
draft step and every game, and an optional **in-game tracker**. Simulations can be **saved, reopened, continued
and exported**. Further menu pages show the **current meta**, **team info** with current official rosters, the
latest **LoL news**, plus About, Terms & conditions and Contact. On launch a short welcome screen offers an
optional, skippable **guided tour**.

It is trained on the GRID professional match data (`lol/` + `meta/` of the STL 2026 hackathon starter) and runs
**fully standalone** from a self-contained 3 MB model bundle. Coaches can **add new matches** (more GRID feeds, a
newer `meta/` folder, or results recorded in the app) and the models adapt.

> **Data license:** the GRID data and anything derived from it (including the trained model bundle) may only be
> used for the hackathon. The bundle is written to `~/.draftcast` on your machine and is not part of this
> repository. Never commit `artifacts/`, bundles or data files (see `.gitignore`).

---

## Prerequisites

**The app requires the GRID match data to build its model before it can run.** The raw data is not included in
this repository (the GRID licence prohibits redistribution). You need the STL 2026 hackathon GRID starter:

```bash
git clone https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git
```

Clone it next to this repository so the paths in the commands below work without changes:

```
parent/
  stl-hackathon-2026-grid-starter/   ← GRID data
  draftcast/                         ← this repo
```

## Quick start

**Step 1 — install**

```bash
cd draftcast
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

**Step 2 — build the model** (one-time; ≈4 min on an Apple-silicon laptop)

This ingests all GRID LoL feeds and meta tables, trains the draft and in-game models, and writes a
self-contained 3 MB bundle to `~/.draftcast/bundle`. The app will not start without this step.

```bash
.venv/bin/draftcast build --grid ../stl-hackathon-2026-grid-starter/lol --meta ../stl-hackathon-2026-grid-starter/meta
```

**Step 3 — launch**

```bash
.venv/bin/draftcast            # native desktop window
.venv/bin/draftcast --browser  # or open in a browser tab
```

The bundle lives in `~/.draftcast/bundle` (override with `--bundle` or `DRAFTCAST_BUNDLE`). Everything in the app
(including the first build and data updates) is also available under **About → Model & data**.
Saved simulations are in `~/.draftcast/simulations/*.json`, settings in `~/.draftcast/settings.json`, the web cache
in `~/.draftcast/cache/`.

**Later: add new matches and fine-tune**

```bash
.venv/bin/draftcast ingest --grid /path/to/new/feeds [--meta /path/to/new/meta] [--mode incremental|full|none]
.venv/bin/draftcast status
.venv/bin/draftcast report   # full held-out metric report (AUC, F1, MCC, R², calibration, 95% CIs)
```

## Installing the macOS app (no Python required)

A pre-built macOS installer is available for coaches and end-users who do not want to run Python.

**[Download Draftcast.dmg](https://github.com/PavloICSA/draftcast/releases)** *(or use the Google Drive link provided in the submission)*

Open the DMG, drag **Draftcast** to your Applications folder, and launch it. The app is fully self-contained — the trained model bundle is embedded inside it. No Python, no terminal, no setup step.

> **To build the installer yourself** (macOS + Homebrew required): see [PACKAGING.md](PACKAGING.md).

---

## Using the app

| Menu | What it does |
|---|---|
| **Draft simulator** | *Machine vs machine*: choose Team A, Team B, the series format and who starts the pick-ban phase (and the game-1 sides); the engine drafts every ban and pick for each player under tournament + Fearless rules and simulates each game until the series is decided (results drawn by probability, or "favourite wins"). *Manual*: you make every ban and pick, player by player, for both teams in draft order; after each draft you get both teams' win chances and enter the real result (or simulate it). *Semi-manual*: you draft your team; the engine counter-drafts the opponent with a two-ply counter-pick search, and the report compares each of your choices with the engine's. Lineups are editable and can be replaced by the **current official roster**. *Saved simulations*: open a report, continue an unfinished series, delete. |
| **Current meta** | Current patch (Riot Data Dragon), the latest official patch notes (leagueoflegends.com), pro presence / ban rate / win rate per champion from the match data, champions not yet seen in pro play. |
| **Team info** | Record, rating, latest lineup, champion pools per player, priority picks, ban habits, best champion pairs, head-to-head — plus the current official roster (Leaguepedia). |
| **LoL news** | Latest official League of Legends news with links to the full articles. |
| **About** | How the models work, accuracy on unseen games, data sources; **Model & data** for status, full metrics, adding new matches and retraining. |
| **Terms & conditions / Contact** | Licences and conditions of use; team contact details (edit `APP_INFO` in `config.py`) and a local feedback form. |

Game rules applied by the simulator: 20-step tournament draft; Fearless (champions picked in a series are locked
for both teams; bans don't lock); game 1 first pick and sides set by the user; from game 2 the loser of the previous
game has **first selection** and chooses a side *or* the pick order, the opponent chooses the other (the engine
decides by minimax over pre-draft win probability). All 173 current champions are available — the 17 never played
in the pro data come from Data Dragon (a snapshot ships with the app for offline use).

**Web sources** (all free and public; the app works offline from its cache and the model bundle):

| Data | Source |
|---|---|
| Patch, complete champion list | Riot **Data Dragon** (official) |
| News, patch notes | **leagueoflegends.com** news page (official) |
| Current team rosters | **Leaguepedia** Cargo API (CC BY-SA) — rate-limited for anonymous use, so cached for 12 h |

## Rules modelled

| Rule | Implementation (`domain/rules.py`) |
|---|---|
| Tournament draft | 20 steps: bans 3+3 · picks B1 R1 R2 B2 B3 R3 · bans 2+2 (second-pick team first) · picks R4 B4 B5 R5 — expressed per *first-pick* / *second-pick* team |
| First selection (2026) | Side and pick order are **independent** inputs (in 2026 data the first-pick team is blue only 46% of the time) |
| Fearless draft | Champions **picked** by either team in earlier games of the series are locked for both teams for the rest of the series; bans don't lock; no reset in the deciding game (verified: zero re-picks in all 744 series) |
| Roles | Each pick is assigned to one of the team's open roles (TOP/JNG/MID/BOT/SUP), so the player's skill on that champion is used |
| In-game buffs | Hand of Baron 180 s, Aspect of the Dragon (Elder) 150 s, dragon soul at 4 drakes (`domain/ingame.py`) |

## Architecture

```
src/draftcast/
  main.py          entry point: launches the desktop app; delegates maintenance commands to cli.py
  app.py           application layer the UI talks to: models + simulator + saves + web data + settings
  simulation.py    draft simulation engine: modes, engine (one-/two-ply counter-pick search), first selection,
                   results, series probability, resume
  save_load.py     save / load / list / delete simulations (versioned JSON, atomic writes), Markdown export
  api.py           web clients (Data Dragon, LoL news, Leaguepedia) with cache, rate-limit and offline handling
  config.py        paths and app info
  cli.py           build / ingest / retrain / status / report
  domain/          rules.py (draft sequence, Fearless, series) · ingame.py (in-game state) — no dependencies
  data/            GRID feed parsing, role inference, MatchStore knowledge base
  features/        knowledge state, draft encoder, in-game features
  model/           the models: DraftNet (network.py), InGameNet (ingame_model.py), training, metrics,
                   calibration, bundle (save/load of the trained models), predictor (inference)
  orchestrator/    service.py (series sessions, ingest/retrain) · analytics.py (scouting) · reporting.py
  ui/              NiceGUI views — shell.py (welcome, tour, menu), simulator_view.py, info_views.py,
                   ingame.py (tracker), data_page.py (model & data), theme.py
  resources/       champions_snapshot.json (official champion list for offline use)
```

Layering: **UI → app.py → (simulation, save_load, api, orchestrator) → model / features / data → domain**. The UI
never touches models, files or the network directly; long work (engine moves, simulations, web requests, training)
runs in worker threads so the window stays responsive. The trained models are stored as a self-contained bundle
(`model/bundle.py`: PyTorch state dicts + JSON vocabularies/metrics + parquet knowledge base) that the app loads
at start-up.

**System requirements:** Python 3.10+, ~1 GB RAM, any recent CPU (Apple GPU / CUDA used for training when
available). The window uses the operating system's web view (no bundled browser), system fonts only and no
external assets.

## The model

**DraftNet** is an AlphaZero-style two-headed network over draft tokens:

* **Tokens:** CLS (draft progress, game number, series format), both **teams** (Elo, form, head-to-head, side,
  first pick, series score), all ten **players** (experience, win rate, performance index, role correspondence,
  pool depth), every **pick** (champion + player-champion skill: games, win rate, performance, recency; team
  comfort; meta win rate/presence; champion-role fit; player-role fit; how often opponents ban it vs this team),
  every **ban** (meta strength, how much it hits the opponent's pools, own ban habit) and the **Fearless locks** that
  hurt each roster's pools most.
* **Trunk:** a transformer encoder (no positional encoding — a draft is a set). Attention between same-side
  tokens learns **synergies**, cross-side attention **counters**, pick×player attention **comfort**.
* **Value head:** P(team A wins) at any draft step. It is exactly antisymmetric (`f(x) − f(swap(x))`), so
  P(A) + P(B) = 1, plus a **wide** linear path on the interpretable features (wide & deep).
* **Policy head:** probability of each legal champion being the next pick/ban of the acting team, from the board
  state, champion embeddings and draft-aware candidate features (fit to the team's *open roles*, open-role player
  skill, team pool, ban habits, meta). This is what captures **priority picks, frequent bans and pools**.
* **Recommendations:** one-ply PUCT — `score = ΔQ + c·P`. For picks ΔQ is the change of the acting team's win
  probability; for bans it is the opponent's gain the ban denies (what they would get if they picked it next).

**Training** (`model/train.py`): leakage-free — each game is encoded with knowledge from *earlier* games only;
random draft prefixes per game teach live prediction; recency-weighted samples follow meta drift; value-loss
gradients into the shared trunk are scaled down so the 20×-richer policy signal shapes representations (the 1-bit
outcome alone overfits); a second phase trains the policy head with the trunk frozen. Hyper-parameters are chosen
on a **time split** (most recent 20% of games held out), then the model is refit on all games.

### The in-game model

Inspired by Vardakis et al., *Prediction of MOBA game events based on In-Game Data*, Entertainment Computing 57
(2026) 101091 — a temporal-transformer approach over in-game time series with deliberately **patch-robust,
genre-fundamental features** (no champion or item ids). That paper predicts imminent deaths; we apply the same
recipe to the match outcome:

* **Input:** one snapshot per game minute of each team's `TeamState` — net worth, XP, kills, towers taken (and how
  many tier-2, tier-3 and nexus towers), inhibitors currently down, turret plates, drakes (soul), Elder, Baron,
  Herald, void grubs, Atakhan, whether the Baron/Elder buff is active, players alive, respawn time remaining,
  vision — plus the clock and the **pre-game prior** (the draft model's estimate).
* **Model:** `InGameNet`, a causal transformer over the minute sequence (each minute's prediction only sees the
  past) plus a wide linear path; antisymmetric like DraftNet. It is compared against gold-lead, logistic regression
  and gradient boosting on the same split (see below) — it is the best or tied at nearly every minute.
* **Live use:** after a manual or semi-manual draft, open *Track this game live* and enter the game state at any
  minute (values carry over; XP and vision are imputed from typical values if left blank). GRID feeds can be
  replayed through both models with `DraftcastService.replay_feed`. Results recorded in
  the app keep their tracked snapshots, so the in-game model also learns from them.

## Accuracy (held-out: the most recent 20% of games, Feb–Oct 2026)

Held-out games are never used for training, epoch selection or calibration (those use an inner split of the
training period). `draftcast report` regenerates the full report — every metric below plus PR AUC, balanced
accuracy, precision/recall, macro F1, RMSE, MAE, McFadden R², confusion matrices and 95% bootstrap intervals —
into `~/.draftcast/bundle/metrics_report.md` and `.json`.

Prediction = P(blue wins). Classification metrics at the 0.5 threshold (positive class: blue wins). **R²** is
Efron's coefficient of determination of the probabilities (1 − Brier / Var(y)); **ECE** = expected calibration
error; **calibration slope** 1.0 = perfectly calibrated (> 1 under-confident, < 1 over-confident).

**Draft model** (344 games):

| Stage | ROC AUC [95% CI] | Accuracy [95% CI] | F1 | MCC | Log-loss | Brier | R² [95% CI] | ECE | Cal. slope |
|---|---|---|---|---|---|---|---|---|---|
| before draft | 0.716 [0.660, 0.771] | 67.7% [62.5, 72.7] | 0.729 | 0.335 | 0.625 | 0.217 | 0.117 [0.062, 0.164] | 0.088 | 1.54 |
| full draft | 0.716 [0.662, 0.770] | 66.6% [61.6, 71.2] | 0.712 | 0.315 | 0.616 | 0.213 | 0.133 [0.064, 0.194] | 0.075 | 1.11 |
| Elo-only baseline | 0.683 [0.625, 0.740] | 65.7% [60.8, 70.4] | 0.697 | 0.301 | 0.641 | 0.223 | 0.090 [0.011, 0.160] | 0.076 | 0.83 |

Policy head: the actual next pick is its top-1 choice 10.8% / top-5 39.7% of the time; next ban 11.8% / 39.5%
(≈160 legal champions per step; best simple heuristic top-5: 22% picks, 32% bans).

**In-game model** (347 games; starts from the draft model's out-of-sample estimate):

| Minute | n | ROC AUC [95% CI] | Accuracy [95% CI] | F1 | MCC | Log-loss | Brier | R² | ECE | ≥ 80% sure → accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 347 | 0.731 [0.678, 0.785] | 70.0% [65.4, 74.9] | 0.744 | 0.385 | 0.601 | 0.205 | 0.164 | 0.055 | 17% of games → 83.3% |
| 10 | 347 | 0.771 [0.724, 0.821] | 72.3% [68.3, 76.9] | 0.758 | 0.435 | 0.565 | 0.191 | 0.222 | 0.058 | 37% → 86.6% |
| 15 | 347 | 0.807 [0.763, 0.850] | 72.9% [68.0, 77.2] | 0.763 | 0.447 | 0.528 | 0.179 | 0.272 | 0.054 | 45% → 87.1% |
| 20 | 347 | 0.849 [0.808, 0.885] | 76.4% [71.8, 80.4] | 0.791 | 0.519 | 0.471 | 0.156 | 0.364 | 0.055 | 50% → **90.2%** |
| 25 | 325 | 0.894 [0.858, 0.928] | 82.8% [78.8, 86.8] | 0.850 | 0.649 | 0.406 | 0.129 | 0.477 | 0.051 | 66% → **90.7%** |
| 30 | 244 | 0.909 [0.869, 0.944] | 81.6% [76.2, 86.5] | 0.838 | 0.628 | 0.372 | 0.119 | 0.518 | 0.046 | 67% → **93.2%** |
| 35 | 124 | 0.892 [0.839, 0.942] | 80.6% [73.4, 87.1] | 0.821 | 0.611 | 0.403 | 0.134 | 0.461 | 0.088 | 52% → **96.9%** |

Baselines on the same games at 15 / 20 / 25 minutes: gold leader 69.7% / 73.2% / 81.2%; logistic regression on
the same state 71.5% / 75.2% / 82.5%.

**Calibration:** temperature scaling is fitted and evaluated in every build. It did not improve held-out log-loss
(full draft 0.616 → 0.620, minute 20 0.471 → 0.477 — the late-2025 calibration split does not transfer to 2026),
so it is not applied (`TrainConfig(calibrate=True)` enables it).

**What this means for coaches:** before the game, most of the predictable signal is *who is playing* (team
strength, form, player skill on their champions) — ~67–68% is a realistic ceiling for pre-game data, and the draft
moves the needle by a few percentage points per decision, which is what the recommendations quantify. Once the
game is underway the picture sharpens: from 20 minutes the model is ≥ 80% sure in about half of the games or more,
and in those it is right 90–97% of the time. Overall accuracy plateaus around 81–83% because games that are still
close at 30–35 minutes are genuinely close.

## Extending with new data

* **More GRID feeds:** `draftcast ingest --grid <folder>` (or *About → Model & data → Add data & update*). Feeds are
  de-duplicated by game id; a feed for a game known only from `meta/` replaces that thinner record.
* **New teams, players or champions** get new embedding rows initialised from the learned *unknown* embedding
  (trained via identity dropout), and their statistics start accumulating immediately.
* **Results recorded in the app** (with any in-game snapshots tracked) are added to the knowledge base right away
  (statistics, Elo, pools); the networks learn from them on the next *Update model*.
* **Incremental** mode fine-tunes the draft network and retrains the in-game network (and first scores the new
  games with the old weights — an honest out-of-sample check stored in the manifest); **full** mode retrains both
  from scratch with fresh validation.

**Does adding data help?** `scripts/extensibility_benchmark.py` replays a season: train on the oldest 60% of
series (2025-01 → 2025-08), add the next 20% as "new data" (→ 2026-02), then predict the newest 20% (2026) with
every training feed deleted. Same 386 future games for every variant:

| Variant | Full-draft AUC | Log-loss | Brier | R² | Minute-10 log-loss | Minute-10 R² | Update time |
|---|---|---|---|---|---|---|---|
| never updated | 0.645 | 0.696 | 0.247 | −0.005 | 0.655 | 0.087 | — |
| + new data, incremental | 0.647 | 0.671 | 0.238 | 0.030 | 0.609 | 0.143 | 54 s |
| + new data, full retrain | **0.660** | **0.651** | **0.230** | **0.065** | **0.584** | **0.183** | 348 s |

New data consistently improves the probabilities (log-loss, Brier, R²); a full retrain gives the most, incremental
gets part of it in a sixth of the time. (Accuracy at the 0.5 threshold moves within its ±4.5-point noise here.)

## Standalone operation

The app runs entirely from the bundle in `~/.draftcast/bundle` — **3.1 MB** (both networks 0.6 MB + the compact
knowledge base of derived tables 2.5 MB) versus 355 MB of raw GRID feeds. Nothing at runtime references the
original dataset. This is tested by `tests/test_extensibility.py::test_runs_standalone_with_training_data_unreadable`,
which runs a full Fearless draft with recommendations and in-game prediction inside a macOS sandbox that denies
every read of the GRID folder, and by the slow extensibility test, which deletes its source feeds before reloading.
The knowledge base is what makes the bundle *extensible* without the original data: new matches are merged into it
and the networks are retrained from it.

**Scaling:** parsing is parallel (745 feeds in ~30 s on 10 cores), training time grows linearly with the number of
games (full build ≈ 6 min for 1.7k games on an Apple-silicon laptop, Apple GPU used when available), inference is
milliseconds per draft step, and the knowledge base grows by ~1.4 KB per game.

## Tests

```bash
.venv/bin/pytest -q -m "not slow"   # rules, models, simulator, save/load, web parsers (faked), simulated UI
.venv/bin/pytest -q -m slow         # trains a small model, ingests a new league, reloads without source data
.venv/bin/python scripts/extensibility_benchmark.py ../stl-hackathon-2026-grid-starter   # ~12 min
```

## Known limitations

* Teams from different leagues rarely meet (only LTA cross-conference games), so cross-league predictions rely on
  Elo scales that are not directly comparable.
* LCK data ends in September 2025; current rosters are taken from each team's latest game in the data and can be
  edited in the app.
* Roles are inferred (GRID leaves them empty); a handful of mid/bot swaps remain ambiguous.
* The in-game model is fed by manual snapshots or by replaying a GRID feed file; there is no live GRID API
  connection in this build.
* Official rosters come from Leaguepedia; in the off-season some roles can be empty — those keep the latest lineup
  from the match data. Players new to the model are simulated as "unknown" until match data about them is added.
* The news page is parsed from the data embedded in leagueoflegends.com; if Riot changes the page format the app
  shows the last cached news and a notice instead of failing.
* In the GRID feeds, team XP and vision only appear from about minute 10; the model reflects that, and manual
  entries impute them from typical values.
* Ban advice is a one-ply what-if ("what if the opponent picked this next"), evaluated at a ban step the network
  never sees with a pick in training — rankings between champions are consistent, absolute "denied" values are
  approximate.
