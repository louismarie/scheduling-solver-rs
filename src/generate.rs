use crate::model::{Alternative, ErrorKind, Machine, Operation, Problem, SolverError};
use crate::search::Random;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct GenerateOptions {
    pub jobs: usize,
    pub machines: usize,
    pub operations_per_job: usize,
    pub alternatives_per_operation: usize,
    pub min_duration: u64,
    pub max_duration: u64,
    pub seed: u64,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            jobs: 10,
            machines: 5,
            operations_per_job: 5,
            alternatives_per_operation: 1,
            min_duration: 1,
            max_duration: 99,
            seed: 1,
        }
    }
}

/// Create generic, reproducible chain jobs. One alternative gives a job shop;
/// multiple alternatives give a flexible job shop. No external data is used.
pub fn generate(options: &GenerateOptions) -> Result<Problem, SolverError> {
    if options.machines == 0
        || options.alternatives_per_operation == 0
        || options.alternatives_per_operation > options.machines
        || options.min_duration == 0
        || options.min_duration > options.max_duration
    {
        return Err(SolverError::new(
            ErrorKind::InvalidOptions,
            "invalid machine, alternative or duration range",
        ));
    }
    let count = options
        .jobs
        .checked_mul(options.operations_per_job)
        .ok_or_else(|| {
            SolverError::new(
                ErrorKind::InvalidOptions,
                "operation count exceeds address capacity",
            )
        })?;
    let mut random = Random::new(options.seed);
    let mut problem = Problem {
        resources: Vec::new(),
        inventories: Vec::new(),
        machines: (0..options.machines)
            .map(|machine| Machine {
                id: format!("m{machine}"),
                ..Machine::default()
            })
            .collect(),
        operations: Vec::with_capacity(count),
    };
    for job in 0..options.jobs {
        let mut route: Vec<_> = (0..options.machines).collect();
        shuffle(&mut route, &mut random);
        for step in 0..options.operations_per_job {
            let index = problem.operations.len();
            let mut candidates: Vec<_> = (0..options.machines).collect();
            shuffle(&mut candidates, &mut random);
            if options.alternatives_per_operation == 1 {
                candidates[0] = route[step % options.machines];
            }
            let alternatives = candidates
                .iter()
                .take(options.alternatives_per_operation)
                .map(|&machine| Alternative {
                    machine,
                    duration: options.min_duration
                        + random.next() % (options.max_duration - options.min_duration + 1),
                })
                .collect();
            problem.operations.push(Operation {
                resources: Vec::new(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                id: format!("j{job}_o{step}"),
                alternatives,
                predecessors: if step == 0 {
                    Vec::new()
                } else {
                    vec![index - 1]
                },
                release: 0,
                due: None,
                weight: 1,
                family: None,
            });
        }
    }
    Ok(problem)
}

fn shuffle(values: &mut [usize], random: &mut Random) {
    for index in (1..values.len()).rev() {
        values.swap(index, random.usize(index + 1));
    }
}
