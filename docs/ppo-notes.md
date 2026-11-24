# PPO / Gymnasium / Elo notes (branch `ppo-gym-elo`, built 2026-10-27)

Plan that drove this: `docs/superpowers/plans/2026-10-27-ppo-gym-elo.md`.
Everything under `output*/` is gitignored, so results and models are recorded here.

## What exists

| File | Role |
|---|---|
| `simulation.py` | `iter_point` generator yields a `TickView` before tick 0 and after each tick; `simulate_point` drains it |
| `observation.py` | `build_obs(view, team)`: 47 floats, mirrored for team 1 so one net plays both sides |
| `ppo_strategy.py` | `PPOStrategy` = GA body + learned `choose_hit`; `play_point` drives `iter_point` and lets model strategies `observe` each tick |
| `foosball_env.py` | `FoosballEnv`: episode = one point, step = one tick, `MultiDiscrete([6,3,2])` = aim x speed x commit, reward +1/-1/0 |
| `train_ppo.py` | SB3 PPO on 12 `SubprocVecEnv` workers; eval CSV every 100k steps; `--selfplay` snapshots |
| `elo.py` | round robin + Bradley-Terry MLE on Elo scale, bootstrap CIs |
| `debug_scripts/golden_points.py` | `--record` / `--check`: exact-output regression of `simulate_point` over 400 points |
| `evolution.py` | only change: `_aim_target(choice, ...)` extracted so GA and PPO share aim primitives |

## Concepts mapped to the code

- **GA genome vs PPO policy.** A genome is a fixed mixture over primitives (e.g. `shot_rate`,
  `aim_gap/wall/player`); the same probabilities apply in every state. The PPO policy is a network
  `obs -> distribution over (aim, speed, commit)`, so the choice depends on state. PPO keeps the GA
  champion's body (hands, positioning, passive rods, skills), so rating gaps come from `choose_hit` only.
- **Episode / step / reward.** One point per episode, one tick per step, +1 scored, -1 conceded, 0
  otherwise. No shaping (a possession-stall rule is an obvious loophole). `timeout` is `truncated`
  so PPO bootstraps V(s); goal / stallout / dead_ball are `terminated`.
- **Generator = control inversion.** The tick loop stays untouched; the trainer resumes it one tick at
  a time and reads state between ticks. RNG call order is unchanged, which is why the golden check matches exactly.
- **PPO pieces.** Advantage = how much better an action was than the value baseline V(s) predicts
  (GAE, `gae_lambda=0.95`, `gamma=0.995`). The clipped ratio (`clip_range=0.2`) is a cheap trust region: updates
  stop pushing once the new policy deviates ~20% from the one that collected the data. The value net is a
  variance-reduction baseline, the same role many round-robin points play in the GA's fitness.
  `ent_coef=0.01` keeps the policy stochastic (a mixed strategy on purpose).
- **Self-play.** Opponent pool sampled per `reset()`: 6 baselines + GA + frozen PPO snapshots (50% snapshots once any exist).
  Same idea as the GA Hall of Fame. From SB3's view it is still single-agent.
- **Mirroring.** Rod x positions are symmetric about 60, so team 1 sees `x -> 120 - x`, `vx -> -vx`,
  `x_offset -> -x_offset`. Actions need no mirroring (aim helpers are team-aware).
- **Bradley-Terry vs incremental Elo.** BT fits all results at once (MM update, order independent) and
  gives CIs by bootstrapping; sequential Elo depends on game order. Elo scale = `400*log10(p)`, mean 1500.

## Results (commit 4d08c61, GA body = run3 champion, 2026-11-24)

Everything below shares one physics commit: the GA champion (`output/run3`, 80 generations), the three
PPO seeds and the ladder. Training speed: about 900 steps/s on 12 workers (Ryzen 3600), 2M steps in about 37 min.

Phase A (2M steps vs the fixed pool), mean win rate vs the 7 fixed opponents (50 pts each, draw = 0.5,
eval noise about +-0.03). "Plateau" = mean of the last 5 evals (1.6M-2.0M):

| Seed | Start | Plateau | Phase B (self-play, 500k) |
|---|---|---|---|
| 0 | 0.39 | 0.45 | 0.41-0.47 |
| 1 | 0.34 | 0.46 | 0.43-0.49 |
| 2 | 0.35 | 0.43 | 0.40-0.47 |

All three seeds learn (+0.08 to +0.11) and plateau around 1.5M steps, so the plateau is not one unlucky run.

Ladder (400 pts per pair, half on each side, 95% bootstrap CI):

| Rank | Agent | Elo | CI |
|---|---|---|---|
| 1 | TiltAndGap | 1550 | 1543-1557 |
| 2 | DefensiveWall | 1549 | 1540-1557 |
| 3 | GA-rank0 | 1533 | 1526-1542 |
| 4 | ReactiveBlock | 1527 | 1519-1535 |
| 5 | PPO-selfplay_s1 | 1492 | 1486-1499 |
| 6 | HardOffense | 1491 | 1482-1500 |
| 7 | PPO-selfplay_s0 | 1488 | 1481-1494 |
| 8 | PPO-vs_pool_s1 | 1487 | 1480-1495 |
| 9 | PPO-selfplay_s2 | 1482 | 1475-1489 |
| 10 | SmackBall | 1479 | 1471-1488 |
| 11 | AimAtGap | 1479 | 1470-1488 |
| 12 | PPO-vs_pool_s2 | 1474 | 1467-1481 |
| 13 | PPO-vs_pool_s0 | 1470 | 1463-1478 |

Reading:
- The GA champion ranks 3rd: clearly above HardOffense, SmackBall and AimAtGap, level with ReactiveBlock
  (CIs overlap), below TiltAndGap and DefensiveWall. Its own 500-point benchmark agrees (`output/run3/benchmark.txt`).
- PPO lands mid-ladder (1470-1492) on every seed, below the GA champion whose body it uses. Since only
  `choose_hit` differs, the learned hit policy is worse than the GA's fixed shot mixture.
- Self-play adds a small, consistent gain: +18, +5, +8 Elo for seeds 0-2 (mean about +10). Only seed 0's CIs
  separate, so call it small but consistent, not proven.
- Resume bullet 3 is true as worded; do not claim PPO beat the GA or the strong baselines.

## Caveats

- `PPOStrategy` reads its body from `output/agents/rank0.json` (= `output/run3/agents/rank0.json`) and falls
  back to a neutral genome if the file is missing.
- GA, PPO and the ladder must share one physics commit. After an intended physics change, rerun all three and
  re-record `output/golden_points.json` with `golden_points.py --record`.
- Models are not in git (`output*/` is ignored). Regenerate with the commands below.
- The earlier results (commit 650fec9, ladder of 2026-10-27) used the champion of a GA run with a team-side
  bug and are superseded.

## Reproduce

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe evolution.py --out-dir output/run3   # then copy output/run3/agents/rank0.json to output/agents/
# per seed <s> in 0 1 2:
.\.venv\Scripts\python.exe train_ppo.py --steps 2000000 --seed <s> --out output/ppo_v2/seed<s>/vs_pool
.\.venv\Scripts\python.exe train_ppo.py --steps 500000 --seed <s> --init output/ppo_v2/seed<s>/vs_pool.zip --selfplay --snap-every 125000 --out output/ppo_v2/seed<s>/selfplay
.\.venv\Scripts\python.exe elo.py --points 400 --ppo vs_pool_s0=output/ppo_v2/seed0/vs_pool.zip --ppo selfplay_s0=output/ppo_v2/seed0/selfplay.zip ...   # same for s1, s2
```

Phase B resume note: `num_timesteps` continues from the loaded model, so callbacks (and the steps/s readout) count from the start step.
Use a fresh `--out` directory per run: the eval CSV appends, and snapshots go next to `--out`.
`<out>_latest.zip` is saved at every eval, so a run can be stopped early and keep its model.

## Ideas not done

- Defense-mode action dimension; a CleanRL-style single-file PPO for understanding; replay GIF.
- Flat eval curve after 1.5M: try bigger batch / higher `ent_coef`, richer observation (predicted contact time), or per-rod actions.
- Throughput (about 900 steps/s) is below the 5,000 ticks/s single-core sim rate; worth profiling `PPOStrategy` / IPC overhead.
