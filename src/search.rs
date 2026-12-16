use crate::decode::{Genome, decode_prepared, genome_from_schedule};
use crate::model::{ErrorKind, LowerBounds, Objective, Problem, Schedule, Score, SolverError};
use crate::validate::{PreparedProblem, prepare, validate_schedule};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SolveOptions {
    pub seed: u64,
    pub max_evaluations: u64,
    pub time_limit_ms: Option<u64>,
    pub threads: usize,
    pub restarts: usize,
    pub objective: Objective,
    pub initial_genome: Option<Genome>,
    pub initial_schedule: Option<Schedule>,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            seed: 1,
            max_evaluations: 10_000,
            time_limit_ms: None,
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            restarts: 8,
            objective: Objective::Makespan,
            initial_genome: None,
            initial_schedule: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SolveStatus {
    Feasible,
    Optimal,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Termination {
    EvaluationLimit,
    TimeLimit,
    LowerBoundReached,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SolveResult {
    pub status: SolveStatus,
    pub termination: Termination,
    pub objective: Objective,
    pub score: Score,
    pub lower_bounds: LowerBounds,
    /// Gap for the primary objective only. Zero tardiness does not prove that
    /// the makespan tie-breaker is optimal.
    pub relative_gap: f64,
    pub schedule: Schedule,
    pub genome: Genome,
    /// Whether public `decode` reproduces every schedule entry.
    pub genome_reproduces_schedule: bool,
    pub seed: u64,
    pub evaluations: u64,
    pub rejected_evaluations: u64,
    pub elapsed_ms: u64,
    pub first_feasible_ms: u64,
    pub threads: usize,
    pub restarts: usize,
    pub deterministic: bool,
}

#[derive(Clone)]
struct Candidate {
    genome: Genome,
    schedule: Schedule,
    score: Score,
    machine_previous: Vec<Option<usize>>,
    machine_next: Vec<Option<usize>>,
    chronological_rank: Vec<u64>,
}

impl Candidate {
    fn new(problem: &Problem, genome: Genome, schedule: Schedule, objective: Objective) -> Self {
        let count = problem.operations.len();
        let score = objective.score(&schedule);
        let mut order: Vec<_> = schedule.operations.iter().collect();
        order.sort_unstable_by_key(|entry| (entry.setup_start, entry.operation));
        let mut chronological_rank = vec![0; count];
        let mut machine_previous = vec![None; count];
        let mut machine_next = vec![None; count];
        let mut last_on_machine = vec![None; problem.machines.len()];
        for (rank, entry) in order.into_iter().enumerate() {
            let index = entry.operation;
            chronological_rank[index] = rank as u64;
            if let Some(previous) = last_on_machine[entry.machine] {
                machine_previous[index] = Some(previous);
                machine_next[previous] = Some(index);
            }
            last_on_machine[entry.machine] = Some(index);
        }
        Self {
            genome,
            schedule,
            score,
            machine_previous,
            machine_next,
            chronological_rank,
        }
    }

    fn better_than(&self, other: &Self) -> bool {
        (self.score, &self.genome) < (other.score, &other.genome)
    }
}

struct RunResult {
    best: Option<Candidate>,
    evaluations: u64,
    rejected: u64,
    timed_out: bool,
    first_feasible_ms: Option<u64>,
}

/// Solve with a finite search decoder-evaluation budget. Seed validation and
/// final validation/replay checks are outside that budget. Evaluation-only runs are
/// reproducible across thread counts. A time limit is checked between decoder
/// evaluations and cannot interrupt a decoder already in progress.
pub fn solve(problem: &Problem, options: &SolveOptions) -> Result<SolveResult, SolverError> {
    let started = Instant::now();
    if options.max_evaluations == 0
        || options.threads == 0
        || options.restarts == 0
        || options.time_limit_ms == Some(0)
    {
        return Err(SolverError::new(
            ErrorKind::InvalidOptions,
            "evaluation, thread, restart and supplied time budgets must be positive",
        ));
    }
    let prepared = prepare(problem)?;
    if let Some(genome) = &options.initial_genome
        && (genome.priorities.len() != problem.operations.len()
            || genome.machine_choices.len() != problem.operations.len())
    {
        return Err(SolverError::new(
            ErrorKind::InvalidGenome,
            "initial genome length differs from operation count",
        ));
    }
    let initial = if let Some(schedule) = &options.initial_schedule {
        let genome = genome_from_schedule(problem, schedule)?;
        let mut schedule = schedule.clone();
        schedule
            .operations
            .sort_unstable_by_key(|entry| entry.operation);
        Some(Candidate::new(problem, genome, schedule, options.objective))
    } else {
        None
    };
    let initial_feasible_ms = initial.as_ref().map(|_| elapsed_ms(started));
    let restarts = options
        .restarts
        .min(usize::try_from(options.max_evaluations).unwrap_or(usize::MAX));
    let threads = options.threads.min(restarts);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| {
            SolverError::new(
                ErrorKind::InvalidOptions,
                format!("cannot create worker pool: {error}"),
            )
        })?;
    let deadline = options.time_limit_ms.map(Duration::from_millis);
    let results: Vec<_> = pool.install(|| {
        (0..restarts)
            .into_par_iter()
            .map(|restart| {
                let budget = options.max_evaluations / restarts as u64
                    + u64::from((restart as u64) < options.max_evaluations % restarts as u64);
                run_search(
                    &prepared,
                    options,
                    restart,
                    budget,
                    started,
                    deadline,
                    initial.as_ref(),
                )
            })
            .collect()
    });
    let mut best = initial;
    let mut first_feasible_ms = initial_feasible_ms;
    let mut evaluations = 0;
    let mut rejected = 0;
    let mut timed_out = false;
    for run in results {
        evaluations += run.evaluations;
        rejected += run.rejected;
        timed_out |= run.timed_out;
        if let Some(first) = run.first_feasible_ms {
            first_feasible_ms = Some(first_feasible_ms.map_or(first, |current| current.min(first)));
        }
        if let Some(candidate) = run.best
            && best.as_ref().is_none_or(|best| candidate.better_than(best))
        {
            best = Some(candidate);
        }
    }
    let Some(best) = best else {
        return Err(SolverError::new(
            ErrorKind::NoSchedule,
            "no representable schedule found within the budget; this does not prove infeasibility",
        ));
    };
    validate_schedule(problem, &best.schedule)?;
    let proven = prepared.bounds.proves(options.objective, &best.schedule);
    let bound = match options.objective {
        Objective::Makespan => prepared.bounds.makespan,
        Objective::WeightedTardiness => prepared.bounds.weighted_tardiness,
    };
    let relative_gap = if best.score.primary == 0 {
        0.0
    } else {
        best.score.primary.saturating_sub(bound) as f64 / best.score.primary as f64
    };
    let genome_reproduces_schedule =
        decode_prepared(&prepared, &best.genome).is_ok_and(|schedule| schedule == best.schedule);
    Ok(SolveResult {
        status: if proven {
            SolveStatus::Optimal
        } else {
            SolveStatus::Feasible
        },
        termination: if proven {
            Termination::LowerBoundReached
        } else if timed_out {
            Termination::TimeLimit
        } else {
            Termination::EvaluationLimit
        },
        objective: options.objective,
        score: best.score,
        lower_bounds: prepared.bounds,
        relative_gap,
        schedule: best.schedule,
        genome: best.genome,
        genome_reproduces_schedule,
        seed: options.seed,
        evaluations,
        rejected_evaluations: rejected,
        elapsed_ms: elapsed_ms(started),
        first_feasible_ms: first_feasible_ms.unwrap_or(0),
        threads,
        restarts,
        deterministic: deadline.is_none(),
    })
}

fn run_search(
    prepared: &PreparedProblem<'_>,
    options: &SolveOptions,
    restart: usize,
    budget: u64,
    started: Instant,
    deadline: Option<Duration>,
    initial: Option<&Candidate>,
) -> RunResult {
    let mut random = Random::new(
        options
            .seed
            .wrapping_add((restart as u64).wrapping_mul(0x9e3779b97f4a7c15)),
    );
    let seed = if restart == 0 {
        options
            .initial_genome
            .clone()
            .or_else(|| initial.map(|candidate| candidate.genome.clone()))
    } else {
        None
    };
    let mut genome = seed.unwrap_or_else(|| seed_genome(prepared, restart, &mut random));
    let mut best = initial.cloned();
    let mut current = initial.cloned();
    let mut stale = 0_u64;
    let mut result = RunResult {
        best: None,
        evaluations: 0,
        rejected: 0,
        timed_out: false,
        first_feasible_ms: None,
    };
    for iteration in 0..budget {
        // Restart zero constructs a candidate even under a very short budget.
        // Other workers check the deadline before starting each evaluation.
        if (iteration > 0 || restart != 0)
            && deadline.is_some_and(|limit| started.elapsed() >= limit)
        {
            result.timed_out = true;
            break;
        }
        if iteration > 0 {
            genome = if stale > 80 && iteration % 32 == 0 {
                let mut candidate = best.as_ref().map_or_else(
                    || seed_genome(prepared, restart, &mut random),
                    |best| best.genome.clone(),
                );
                perturb(&mut candidate, prepared, &mut random, stale);
                candidate
            } else if let Some(current) = &current {
                mutate(current, prepared, options.objective, &mut random)
            } else {
                seed_genome(prepared, restart + iteration as usize, &mut random)
            };
        }
        result.evaluations += 1;
        let Ok(schedule) = decode_prepared(prepared, &genome) else {
            result.rejected += 1;
            stale += 1;
            continue;
        };
        result
            .first_feasible_ms
            .get_or_insert_with(|| elapsed_ms(started));
        let score = options.objective.score(&schedule);
        let improved = best
            .as_ref()
            .is_none_or(|best| (score, &genome) < (best.score, &best.genome));
        if improved {
            stale = 0;
        } else {
            stale += 1;
        }
        let accept = current.as_ref().is_none_or(|current| {
            if score <= current.score {
                return true;
            }
            let difference = if score.primary == current.score.primary {
                score.secondary.saturating_sub(current.score.secondary)
            } else {
                score.primary.saturating_sub(current.score.primary)
            };
            let scale = current.score.primary.max(current.score.secondary).max(1) as f64;
            let temperature = if stale > 200 { 0.025 } else { 0.005 };
            random.unit() < (-(difference as f64) / (scale * temperature)).exp()
        });
        if improved || accept {
            let candidate = Candidate::new(
                prepared.problem,
                genome.clone(),
                schedule,
                options.objective,
            );
            if improved {
                best = Some(candidate.clone());
            }
            if accept {
                current = Some(candidate);
            }
        }
        if best
            .as_ref()
            .is_some_and(|best| prepared.bounds.proves(options.objective, &best.schedule))
        {
            break;
        }
        if stale > 400 {
            current = best.clone();
            stale = 120;
        }
    }
    result.best = best;
    result
}

fn seed_genome(prepared: &PreparedProblem<'_>, strategy: usize, random: &mut Random) -> Genome {
    let problem = prepared.problem;
    let count = problem.operations.len();
    let mut genome = Genome {
        priorities: vec![0; count],
        machine_choices: vec![0; count],
    };
    let mut loads = vec![0_u128; problem.machines.len()];
    for &index in &prepared.topological {
        let operation = &problem.operations[index];
        genome.priorities[index] = match strategy % 6 {
            0 => u64::MAX - prepared.remaining[index],
            1 => prepared.min_durations[index],
            2 => operation.due.unwrap_or(u64::MAX),
            3 => index as u64,
            _ => random.next(),
        };
        let choice = if strategy >= 5 && random.usize(4) == 0 {
            random.usize(operation.alternatives.len())
        } else {
            operation
                .alternatives
                .iter()
                .enumerate()
                .min_by_key(|(_, alternative)| {
                    let load = if strategy % 3 == 1 {
                        0
                    } else {
                        loads[alternative.machine]
                    };
                    (
                        load + u128::from(alternative.duration),
                        alternative.duration,
                        alternative.machine,
                    )
                })
                .map_or(0, |(choice, _)| choice)
        };
        genome.machine_choices[index] = choice;
        let alternative = &operation.alternatives[choice];
        loads[alternative.machine] += u128::from(alternative.duration);
    }
    genome
}

fn mutate(
    current: &Candidate,
    prepared: &PreparedProblem<'_>,
    objective: Objective,
    random: &mut Random,
) -> Genome {
    let mut genome = current.genome.clone();
    let count = genome.priorities.len();
    if count == 0 {
        return genome;
    }
    let critical = critical_operations(prepared.problem, current, objective);
    let target = if !critical.is_empty() && random.usize(4) != 0 {
        critical[random.usize(critical.len())]
    } else {
        random.usize(count)
    };
    match random.usize(10) {
        0..=3 => {
            let previous = current.machine_previous[target];
            let next = current.machine_next[target];
            let neighbor = if previous.is_some() && (next.is_none() || random.usize(2) == 0) {
                previous
            } else {
                next
            };
            if let Some(neighbor) = neighbor {
                genome.priorities = current.chronological_rank.clone();
                genome.priorities.swap(target, neighbor);
            }
        }
        4..=6 => {
            let alternatives = prepared.problem.operations[target].alternatives.len();
            if alternatives > 1 {
                let old = genome.machine_choices[target] % alternatives;
                genome.machine_choices[target] =
                    (old + 1 + random.usize(alternatives - 1)) % alternatives;
            } else {
                genome.priorities[target] = random.next();
            }
        }
        _ => {
            if random.usize(2) == 0 {
                genome.priorities.swap(target, random.usize(count));
            } else {
                genome.priorities[target] = random.next();
            }
        }
    }
    genome
}

fn perturb(genome: &mut Genome, prepared: &PreparedProblem<'_>, random: &mut Random, stale: u64) {
    if genome.priorities.is_empty() {
        return;
    }
    let count = genome.priorities.len();
    let changes = (count / if stale > 200 { 3 } else { 8 }).max(2).min(count);
    for _ in 0..changes {
        let index = random.usize(count);
        genome.priorities[index] = random.next();
        genome.machine_choices[index] =
            random.usize(prepared.problem.operations[index].alternatives.len());
    }
}

fn critical_operations(
    problem: &Problem,
    candidate: &Candidate,
    objective: Objective,
) -> Vec<usize> {
    let schedule = &candidate.schedule;
    let mut current = match objective {
        Objective::Makespan => schedule
            .operations
            .iter()
            .max_by_key(|entry| (entry.end, entry.operation)),
        Objective::WeightedTardiness => schedule.operations.iter().max_by_key(|entry| {
            let operation = &problem.operations[entry.operation];
            let tardiness = operation.due.map_or(0, |due| entry.end.saturating_sub(due));
            (
                u128::from(tardiness) * u128::from(operation.weight),
                entry.end,
            )
        }),
    };
    let mut chain = Vec::new();
    while let Some(entry) = current {
        chain.push(entry.operation);
        let predecessor = problem.operations[entry.operation]
            .predecessors
            .iter()
            .map(|&index| &schedule.operations[index]);
        let machine_predecessor =
            candidate.machine_previous[entry.operation].map(|index| &schedule.operations[index]);
        current = predecessor
            .chain(machine_predecessor)
            .max_by_key(|entry| (entry.end, entry.operation));
    }
    chain
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// SplitMix64 keeps the seed mapping independent of external RNG versions.
pub(crate) struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    pub fn usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            return 0;
        }
        ((u128::from(self.next()) * upper as u128) >> 64) as usize
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
    }
}
