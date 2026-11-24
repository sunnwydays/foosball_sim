from dataclasses import dataclass, field as dc_field
from typing import Optional
import heapq
import json
import math
import os

import numpy as np
import random
from itertools import combinations

import config
from field import BallState, Field, Rod, SwingCommitment
from monte_carlo import run_monte_carlo
from strategy import (Strategy, _predict_contact, _best_wall_shot, _best_player_deflection,
                      SmackBall, AimAtGap, HardOffense, DefensiveWall, TiltAndGap, ReactiveBlock)

# config, move this to config.py later perhaps
N_GENERATIONS = 50
# i think we use either this OR N_GENERATIONS? if improvement is less than this
# amount for N_PLATEAU generations, then stop
T_PLATEAU = 0.01
N_PLATEAU = 5

RR_POINTS = 16
# fixed opponents in fitness: round-robin alone only rewards beating siblings,
# so a converged population never learns to beat styles it doesn't contain
BASE_POINTS = 32        # per agent per baseline
HOF_SAMPLE = 6          # past champions each agent plays per generation
HOF_POINTS = 16         # per agent per sampled champion
FITNESS_WEIGHTS = {"rr": 1.0, "base": 1.0, "hof": 1.0}  # renormalized over the parts present
SEED = None             # set by --seed; recorded in run_config.json
BENCHMARK_POINTS = 500  # per baseline, final benchmark of the champion
GEN_BENCH_POINTS = 40   # per baseline, each generation's best (RR win rate is
                        # relative to the population, so it can't show progress)
MIN_HOF_WR = 0.2
N_PARENTS = 2 # undefined behaviour if != 2
POP_SIZE = 50
N_ELITE = 2
TOURNAMENT_SIZE = 3
MUTATION_RATE = 0.2
MUTATION_STRENGTH = {"skill": 0.06, "shot": 0.13, "pass": 0.13, "indep": 0.08}
N_MIGRATE = 2 # currently unused
N_WORKERS = 0   # 0 = use all CPU cores

Genome = np.ndarray

GENE_GROUPS = {
    "skill": ["accuracy", "power_consistency", "movement_control"],
    "shot":  ["aim_at_gap", "aim_off_wall", "aim_off_player"],
    "pass":  ["pass_forward", "pass_back", "pass_side"],
    "indep": ["offensive_bias", "shot_rate", "shot_speed",
              "lift_attackers",
              "passive_x_offset_attack", "passive_x_offset_defense",
              "defensive_activity", "anticipation"],
}

_OFFSETS = {}
idx = 0
for name, genes in GENE_GROUPS.items():
    _OFFSETS[name] = (idx, idx + len(genes))
    idx += len(genes)
GENOME_SIZE = idx  # 17

# indep genes held at a fixed value instead of evolved; they stay in the genome so
# saved agents still load. shot_speed and anticipation have no cost and sat at 1.0
# in every top agent of runs 1 and 2. Delete an entry to evolve the gene again.
FROZEN_GENES = {"shot_speed": 1.0, "anticipation": 1.0}
_FROZEN_IDX = {_OFFSETS["indep"][0] + GENE_GROUPS["indep"].index(name): value
               for name, value in FROZEN_GENES.items()}

BASELINES = {
    "SmackBall":     SmackBall,
    "AimAtGap":      AimAtGap,
    "HardOffense":   HardOffense,
    "DefensiveWall": DefensiveWall,
    "TiltAndGap":    TiltAndGap,
    "ReactiveBlock": ReactiveBlock,
}

@dataclass
class EvolutionHistory:
    gen:          list[int]   = dc_field(default_factory=list)
    best_wr:      list[float] = dc_field(default_factory=list)
    mean_wr:      list[float] = dc_field(default_factory=list)
    min_wr:       list[float] = dc_field(default_factory=list)
    std_wr:       list[float] = dc_field(default_factory=list)
    best_genomes: list        = dc_field(default_factory=list)  # list of np.ndarray (GENOME_SIZE,)
    bench_wr:     list[dict]  = dc_field(default_factory=list)  # best genome's win rate vs each baseline
    best_parts:   list[dict]  = dc_field(default_factory=list)  # best genome's fitness components (rr/base/hof)

def _pin_frozen(genome: Genome) -> Genome:
    for i, value in _FROZEN_IDX.items():
        genome[i] = value
    return genome

def _group(genome: Genome, name: str) -> Genome:
    """Slice the genes belonging to a named group out of the flat genome array."""
    lo, hi = _OFFSETS[name]
    return genome[lo:hi]


class Agent:
    def __init__(self, genome: np.ndarray) -> None:
        self.genome: Genome = genome
        self.fitness: float = 0.0

    def __lt__(self, other: "Agent") -> bool:
        return self.fitness < other.fitness

    def __gt__(self, other: "Agent") -> bool:
        return self.fitness > other.fitness

def _weighted_choice(weights, total=None) -> int:
    """Index drawn with probability proportional to `weights` (cheaper than np.random.choice)."""
    if total is None:
        total = sum(weights)
    r = random.random() * total
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w
        if r < acc:
            return i
    return len(weights) - 1


class ParameterizedStrategy(Strategy):
    """Strategy whose decisions are driven by a float genome vector."""

    def __init__(self, genome: Genome) -> None:
        self.genome = genome
        self.accuracy, self.power_consistency, self.movement_control = _group(genome, "skill")
        self.aim_gap, self.aim_wall, self.aim_player                = _group(genome, "shot")
        self.pass_fwd, self.pass_back, self.pass_side               = _group(genome, "pass")
        (self.offensive_bias, self.shot_rate, self.shot_speed,
         self.lift_atk,
         self.passive_x_off_atk, self.passive_x_off_def,
         self.defensive_activity, self.anticipation)               = _group(genome, "indep")

    def choose_hands(
        self,
        team_rods: list[tuple[int, Rod]],
        ball: BallState,
        field: Field,
        n_hands: int,
    ) -> set[int]:
        # Grab rods by predicted contact time (including end-wall bounces) so
        # SWITCH_DELAY expires before the ball arrives; offensive_bias biases
        # toward attacking rods when TTC is similar.
        # Genes: offensive_bias

        team = team_rods[0][1].team
        attack_dir = 1 if team == 0 else -1
        speed = math.sqrt(ball.vx ** 2 + ball.vy ** 2)

        def score(pair):
            _, rod = pair
            contact = _predict_contact(ball, rod)
            if contact is not None:
                ttc, _ = contact
                dist_score = -ttc * (speed if speed > 1e-6 else 1.0)
            else:
                dist_score = -abs(rod.x - ball.x)
            attack_score = (rod._base_x - field.depth / 2) * attack_dir
            return dist_score + self.offensive_bias * attack_score

        best = heapq.nlargest(n_hands, team_rods, key=score)
        return {rod_idx for rod_idx, _ in best}

    def choose_pos(
        self,
        controlled_rods: list[tuple[int, Rod]],
        ball: BallState,
        field: Field,
    ) -> dict[int, tuple[float, float, bool]]:
        # Defending rods always track ball/trajectory. Attacking rods lerp between
        # tracking and field center based on defensive_activity.
        # Genes: movement_control, defensive_activity, lift_atk
        if not controlled_rods:  # every hand is mid-switch
            return {}

        team = controlled_rods[0][1].team
        attack_dir = 1 if team == 0 else -1
        targets = {}

        for rod_idx, rod in controlled_rods:
            rod.movement_control = self.movement_control
            is_attacking = (rod._base_x - field.depth / 2) * attack_dir > 0

            track_y = self._predicted_y(rod, ball, field)

            # - defending rods always track the ball
            # - attacking rods lerp between tracking (defensive_activity=1) and 
            #   field center (defensive_activity=0)
            target_y_abs = track_y if not is_attacking else (
                track_y * self.defensive_activity + (field.width / 2) * (1 - self.defensive_activity)
            )
            target_y_offset = self._cover_offset(rod, target_y_abs)

            # x_offset: defensive_activity=1 → max forward lean, 0.5 → neutral, 0 → lean back
            x_offset = (self.defensive_activity - 0.5) * 2 * config.ROD_X_REACH * attack_dir

            # Flip rod up to let a teammate's shot from behind pass
            up = self._shot_from_behind(rod, ball)

            targets[rod_idx] = (target_y_offset, x_offset, up)

        return targets

    def choose_passive(
        self,
        passive_rods: list[tuple[int, Rod]],
        ball: BallState,
        field: Field,
    ) -> dict[int, tuple[float, bool]]:
        # Lean and flip uncontrolled rods based on their attacking/defending role.
        # Genes: passive_x_off_atk, passive_x_off_def, lift_atk
        if not passive_rods:
            return {}
        
        rod_positions = {}

        team = passive_rods[0][1].team
        attack_dir = 1 if team == 0 else -1

        for rod_idx, rod in passive_rods:
            is_attacking = (rod._base_x - field.depth / 2) * attack_dir > 0
            if is_attacking:
                # center at 0 to include forward and backward lean; attack_dir
                # makes "forward" mean toward the opponent on either side
                x_offset = (self.passive_x_off_atk - 0.5) * 2 * config.ROD_X_REACH * attack_dir
                ball_progress = ball.x / field.depth if team == 0 else 1.0 - ball.x / field.depth
                up = ball_progress < self.lift_atk
            else:
                x_offset = (self.passive_x_off_def - 0.5) * 2 * config.ROD_X_REACH * attack_dir
                up = False

            rod_positions[rod_idx] = x_offset, up
        
        return rod_positions
    
    def _aim_target(
        self, choice: int, rod: Rod, ball: BallState, field: Field,
    ) -> tuple[float, float]:
        """Aim point for one primitive. 0 gap, 1 off wall, 2 off player,
        3 pass forward, 4 pass back, 5 pass side. Shared by the GA's sampled
        choice and PPOStrategy's learned one, so both mean the same thing."""
        goal = field.goal_for_attacker(rod.team)
        aim_x, aim_y = goal.x, (goal.y_min + goal.y_max) / 2
        if choice == 0:
            return self._find_gap_target(rod, ball, field)
        if choice == 1:
            return _best_wall_shot(rod, ball, field, aim_x, aim_y)
        if choice == 2:
            if rod.team == 0:
                opp_passive = [r for r in field.rods if r.team != rod.team and r.x > rod.x and not r.controlled]
            else:
                opp_passive = [r for r in field.rods if r.team != rod.team and r.x < rod.x and not r.controlled]
            if opp_passive:
                return _best_player_deflection(rod, ball, field, aim_x, aim_y)
            return self._find_gap_target(rod, ball, field)
        if choice == 3:
            return self._aim_forward(rod, ball, field)
        if choice == 4:
            return self._aim_back(rod, ball, field)
        return self._aim_side(rod, ball, field)

    def choose_hit(
        self,
        rod: Rod,
        ball: BallState,
        field: Field,
        t: float,
    ) -> Optional[SwingCommitment]:
        # Sample shot vs pass decision, then aim and apply skill noise.
        # Genes: shot_rate, shot_speed, accuracy, power_consistency, aim_gap/wall/player, pass_fwd/back/side

        rod.accuracy          = self.accuracy
        rod.power_consistency = self.power_consistency
        rod.anticipation      = self.anticipation

        team = rod.team
        intended_speed = config.HIT_SPEED * (0.5 + 0.5 * self.shot_speed)

        def aim() -> tuple[float, float]:
            if random.random() < self.shot_rate:
                # shoot
                shot_choice = _weighted_choice((self.aim_gap, self.aim_wall, self.aim_player))
                return self._aim_target(shot_choice, rod, ball, field)

            # pass
            # Suppress pass_back near opponent goal: retreating from scoring position has no value
            forward_frac = rod.x / field.depth if team == 0 else 1.0 - rod.x / field.depth
            adjusted_back = self.pass_back * (1.0 - forward_frac)

            # Availability: only weight options that have a valid target
            if team == 0:
                has_fwd  = any(r.team == team and r.x > rod.x for r in field.rods)
                has_back = any(r.team == team and r.x < rod.x for r in field.rods)
            else:
                has_fwd  = any(r.team == team and r.x < rod.x for r in field.rods)
                has_back = any(r.team == team and r.x > rod.x for r in field.rods)
            has_side = len(rod.player_positions) > 1

            pass_weights = (
                self.pass_fwd  * has_fwd,
                adjusted_back  * has_back,
                self.pass_side * has_side,
            )
            total = sum(pass_weights)
            if total == 0:
                goal = field.goal_for_attacker(team)
                return goal.x, (goal.y_min + goal.y_max) / 2
            pass_choice = _weighted_choice(pass_weights, total)
            return self._aim_target(3 + pass_choice, rod, ball, field)

        return self._commit_swing(rod, ball, field, t, aim, intended_speed)


def save_agent(agent: "Agent", path: str, metadata: dict | None = None) -> None:
    obj: dict = {"genome": agent.genome.tolist()}
    if metadata:
        obj["metadata"] = metadata
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def load_agent(path: str) -> tuple["Agent", dict]:
    with open(path) as f:
        obj = json.load(f)
    return Agent(np.array(obj["genome"])), obj.get("metadata", {})

def initialize_population() -> list[Agent]:
    """
    Create POP_SIZE agents with randomized genomes.
    Normalized groups (skill, shot, pass) are sampled from a Dirichlet
    distribution so they sum to 1. Independent genes are uniform [0, 1].
    """
    population = []
    for _ in range(POP_SIZE):
        parts = []
        for name, genes in GENE_GROUPS.items():
            if name == "indep":
                parts.append(np.random.uniform(0.0, 1.0, len(genes)))
            else:
                parts.append(np.random.dirichlet(np.ones(len(genes))))
        population.append(Agent(_pin_frozen(np.concatenate(parts))))
    return population

def _make_pool():
    # ProcessPoolExecutor, not multiprocessing.Pool: if a worker dies, Pool.map
    # silently waits forever on the lost task, while this raises BrokenProcessPool
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(N_WORKERS if N_WORKERS > 0 else None)  # None -> cpu_count()

def _matchup_worker(args: tuple[np.ndarray, np.ndarray]) -> tuple[int, int, int]:
    # half the points on each side, so fitness doesn't depend on which team
    # an agent happens to play (the lower population index used to always be team 0)
    g0, g1 = args
    half = RR_POINTS // 2
    a = run_monte_carlo(
        Field(),
        {0: ParameterizedStrategy(g0), 1: ParameterizedStrategy(g1)},
        n_simulations=half,
    )
    b = run_monte_carlo(
        Field(),
        {0: ParameterizedStrategy(g1), 1: ParameterizedStrategy(g0)},
        n_simulations=RR_POINTS - half,
    )
    return (a.team0_wins + b.team1_wins, a.team1_wins + b.team0_wins,
            a.n_simulations + b.n_simulations)

Opponent = str | np.ndarray  # baseline name or genome

def _make_strategy(opp: Opponent) -> Strategy:
    return BASELINES[opp]() if isinstance(opp, str) else ParameterizedStrategy(opp)

def _bench_worker(args: tuple[np.ndarray, Opponent, int, int]) -> tuple[int, int, int]:
    """Genome on `side` vs an opponent: (genome wins, opponent wins, points)."""
    genome, opp, n_points, side = args
    result = run_monte_carlo(
        Field(),
        {side: ParameterizedStrategy(genome), 1 - side: _make_strategy(opp)},
        n_simulations=n_points,
    )
    if side == 0:
        return result.team0_wins, result.team1_wins, result.n_simulations
    return result.team1_wins, result.team0_wins, result.n_simulations

def benchmark(genome: Genome, n_points: int, pool) -> dict[str, tuple[int, int, int]]:
    """Play genome against every baseline, half on each side: {name: (wins, losses, points)}."""
    # split each baseline into chunks so the work spreads across all workers
    n_chunks = 4  # even, so both sides get the same number of chunks
    chunk = math.ceil(n_points / n_chunks)
    args = [(genome, name, chunk, i % 2) for name in BASELINES for i in range(n_chunks)]
    results = list(pool.map(_bench_worker, args))

    out = {name: (0, 0, 0) for name in BASELINES}
    for (_, name, _, _), (w, l, g) in zip(args, results):
        w0, l0, g0 = out[name]
        out[name] = (w0 + w, l0 + l, g0 + g)
    return out

def rr_tourney(population: list[Agent], pool=None) -> list[float]:
    if pool is None:
        with _make_pool() as pool:
            return rr_tourney(population, pool)

    n = len(population)
    pairs = list(combinations(range(n), 2))
    args = [(population[i].genome, population[j].genome) for i, j in pairs]
    results = list(pool.map(_matchup_worker, args))

    wins  = [0] * n
    games = [0] * n
    for (i, j), (w0, w1, g) in zip(pairs, results):
        wins[i]  += w0;  wins[j]  += w1
        games[i] += g;   games[j] += g

    return [wins[i] / games[i] for i in range(n)]

def fixed_tourney(population: list[Agent], opponents: list[Opponent], n_points: int,
                  pool) -> list[float]:
    """Each agent's win rate vs a fixed opponent list, half the points on each side."""
    half = n_points // 2
    args = [(agent.genome, opp, n, side)
            for agent in population for opp in opponents
            for side, n in ((0, half), (1, n_points - half))]
    results = list(pool.map(_bench_worker, args))

    per_agent = 2 * len(opponents)
    wins  = [0] * len(population)
    games = [0] * len(population)
    for k, (w, _, g) in enumerate(results):
        wins[k // per_agent]  += w
        games[k // per_agent] += g
    return [w / g for w, g in zip(wins, games)]

def evaluate(population: list[Agent], hof: list[Genome],
             pool) -> tuple[list[float], dict[str, list[float]]]:
    """Fitness = weighted mean of round-robin, baseline and Hall of Fame win rates."""
    parts = {
        "rr":   rr_tourney(population, pool),
        "base": fixed_tourney(population, list(BASELINES), BASE_POINTS, pool),
    }
    if hof:
        # one sample per generation, shared by every agent so scores stay comparable
        sample = random.sample(hof, min(HOF_SAMPLE, len(hof)))
        parts["hof"] = fixed_tourney(population, sample, HOF_POINTS, pool)

    total_w = sum(FITNESS_WEIGHTS[k] for k in parts)
    scores = [sum(FITNESS_WEIGHTS[k] * parts[k][i] for k in parts) / total_w
              for i in range(len(population))]
    return scores, parts

def _get_parents(population: list[Agent], scores: list[float]):
    parents = []

    # tournament selection
    for _ in range(N_PARENTS):
        candidates = random.sample(range(POP_SIZE), TOURNAMENT_SIZE)
        best = max(candidates, key=lambda i: scores[i])
        parents.append(population[best])

    return parents

def  _crossover(parents: list[Agent]) -> Agent:
    p0, p1 = parents[0].genome, parents[1].genome
    child_genome = np.empty(GENOME_SIZE)

    for name in GENE_GROUPS:
        lo, hi = _OFFSETS[name]
        if name == "indep":
            # gene-by-gene: each gene independently from either parent
            mask = np.random.rand(hi - lo) < 0.5
            child_genome[lo:hi] = np.where(mask, p0[lo:hi], p1[lo:hi])
        else:
            # block-level: take entire normalized group from one parent
            src = p0 if random.random() < 0.5 else p1
            child_genome[lo:hi] = src[lo:hi]

    return Agent(child_genome)

def _mutate(agent: Agent) -> Agent:
    genome = agent.genome.copy()

    for name in GENE_GROUPS:
        lo, hi = _OFFSETS[name]
        mask = np.random.rand(hi - lo) < MUTATION_RATE
        genome[lo:hi] += mask * np.random.normal(0, MUTATION_STRENGTH[name], hi - lo)

        if name == "indep":
            genome[lo:hi] = np.clip(genome[lo:hi], 0.0, 1.0)
        else:
            genome[lo:hi] = np.maximum(genome[lo:hi], 0.0)
            total = genome[lo:hi].sum()
            if total > 0:
                genome[lo:hi] /= total
            else:
                # degenerate: all genes zeroed out, reset to uniform
                genome[lo:hi] = np.ones(hi - lo) / (hi - lo)

    return Agent(_pin_frozen(genome))
        
# genomes -> parents -> children
def make_children(population: list[Agent], scores: list[float]):
    elite_idx = sorted(range(len(scores)), key=lambda i: scores[i],
                       reverse=True)[:N_ELITE]
    children = [population[i] for i in elite_idx]

    for _ in range(POP_SIZE - N_ELITE):
        parents = _get_parents(population, scores)
        child = _mutate(_crossover(parents))
        children.append(child)

    return children


def _record(history: EvolutionHistory, gen: int, scores: list[float], population: list["Agent"],
            bench: dict[str, tuple[int, int, int]], parts: dict[str, list[float]]) -> None:
    arr = np.array(scores)
    best_idx = int(np.argmax(arr))
    history.gen.append(gen)
    history.best_wr.append(float(arr.max()))
    history.mean_wr.append(float(arr.mean()))
    history.min_wr.append(float(arr.min()))
    history.std_wr.append(float(arr.std()))
    history.best_genomes.append(population[best_idx].genome.copy())
    history.bench_wr.append({name: w / g for name, (w, _, g) in bench.items()})
    history.best_parts.append({k: float(v[best_idx]) for k, v in parts.items()})

def save_history(history: EvolutionHistory, path: str) -> None:
    obj = {k: v for k, v in history.__dict__.items() if k != "best_genomes"}
    obj["best_genomes"] = [g.tolist() for g in history.best_genomes]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)

def _run_config() -> dict:
    return {
        "POP_SIZE": POP_SIZE, "N_GENERATIONS": N_GENERATIONS, "N_ELITE": N_ELITE,
        "TOURNAMENT_SIZE": TOURNAMENT_SIZE, "MUTATION_RATE": MUTATION_RATE,
        "MUTATION_STRENGTH": MUTATION_STRENGTH, "RR_POINTS": RR_POINTS,
        "BASE_POINTS": BASE_POINTS, "HOF_SAMPLE": HOF_SAMPLE, "HOF_POINTS": HOF_POINTS,
        "FITNESS_WEIGHTS": FITNESS_WEIGHTS, "FROZEN_GENES": FROZEN_GENES,
        "GEN_BENCH_POINTS": GEN_BENCH_POINTS, "BENCHMARK_POINTS": BENCHMARK_POINTS,
        "SEED": SEED,
    }

def main(out_dir: str = "output") -> None:
    import time
    history = EvolutionHistory()
    population = initialize_population()
    hof: list[Genome] = []  # each generation's champion, sampled as fixed opponents
    os.makedirs(f"{out_dir}/agents", exist_ok=True)
    with open(f"{out_dir}/run_config.json", "w") as f:
        json.dump(_run_config(), f, indent=2)

    with _make_pool() as pool:
        for gen in range(N_GENERATIONS + 1):  # last pass only scores the final population
            t0 = time.perf_counter()
            scores, parts = evaluate(population, hof, pool)
            best = population[int(np.argmax(scores))]
            bench = benchmark(best.genome, GEN_BENCH_POINTS, pool)
            elapsed = time.perf_counter() - t0

            # elites carry over, so the same champion can win several generations in a row
            if not hof or not np.array_equal(hof[-1], best.genome):
                hof.append(best.genome.copy())

            _record(history, gen, scores, population, bench, parts)
            # checkpoint every generation so a crash or sleep doesn't lose the run
            save_history(history, f"{out_dir}/evolution_history.json")
            save_agent(best, f"{out_dir}/agents/best_latest.json", {"gen": gen})

            bw = history.bench_wr[-1]
            bp = "  ".join(f"{k}={v:.2f}" for k, v in history.best_parts[-1].items())
            print(f"gen {gen:02d}  best_fit={history.best_wr[-1]:.3f}  mean_fit={history.mean_wr[-1]:.3f}"
                  f"  [{bp}]  hof={len(hof)}"
                  f"  vs baselines: min={min(bw.values()):.2f} mean={np.mean(list(bw.values())):.2f}"
                  f"  ({elapsed:.1f}s)", flush=True)

            if gen < N_GENERATIONS:
                population = make_children(population, scores)

        ranked = sorted(zip(scores, population), key=lambda x: x[0], reverse=True)
        for rank, (wr, agent) in enumerate(ranked[:5]):
            path = f"{out_dir}/agents/rank{rank}.json"
            save_agent(agent, path, {"win_rate": round(wr, 4), "rank": rank})
            print(f"  rank {rank}  fit={wr:.3f}  -> {path}")

        bench = benchmark(ranked[0][1].genome, BENCHMARK_POINTS, pool)

    lines = [f"Benchmark (rank 0 vs hardcoded strategies, {BENCHMARK_POINTS} points each):"]
    for name, (w, l, g) in bench.items():
        # if decisive points were coin flips, wins ~ Binomial(w + l, 0.5),
        # so z = (w - l) / sqrt(w + l); |z| < 2 is within noise
        z = (w - l) / math.sqrt(w + l) if w + l else 0.0
        verdict = "WIN" if z >= 2 else "LOSS" if z <= -2 else "TIE"
        lines.append(f"  vs {name:<16}  {w / g:.3f} - {l / g:.3f}  (draw {(g - w - l) / g:.3f})"
                     f"  z={z:+.1f}  {verdict}")
    print("\n" + "\n".join(lines))
    with open(f"{out_dir}/benchmark.txt", "w") as f:
        f.write("\n".join(lines) + "\n")

    from visualization import plot_evolution_stats
    plot_evolution_stats(history, save_path=f"{out_dir}/evolution_stats.png")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true", help="tiny run under cProfile")
    parser.add_argument("--out-dir", default=None, help="default: output (output/profile with --profile)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seeds the initial population, selection and mutation "
                             "(match outcomes in worker processes stay unseeded)")
    cli = parser.parse_args()
    if cli.seed is not None:
        SEED = cli.seed
        random.seed(SEED)
        np.random.seed(SEED)

    if cli.profile:
        import cProfile, pstats, io
        # use small params so profiling finishes quickly
        POP_SIZE = 6
        N_GENERATIONS = 1
        pr = cProfile.Profile()
        pr.enable()
        main(cli.out_dir or "output/profile")
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(25)
        print(s.getvalue())
    else:
        main(cli.out_dir or "output")



# -------------------------------------------------------
# ---------   to add on after basics done   -------------
# -------------------------------------------------------

# - island model; first learn what problem it solves
# - MAP-Elites; learn what problem it solves

# 50 genomes -> f genomes, only those that pass the hall of fame
# finish implementing this later, after discovering why we need it
# def filter_hof(population):
#     filtered_population = []
#     for individual in population:
#         for hardcoded in hall_of_fame:
#             res = run_monte_carlo(individual, hardcoded)
#             if res.winrate >= min_hof_wr:
#                 filtered_population.append(individual)

#     return filtered_population