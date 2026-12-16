use clap::{Parser, Subcommand, ValueEnum};
use scheduling_solver::{
    GenerateOptions, Genome, Objective, Problem, Schedule, SolveOptions, generate, solve,
    validate_problem, validate_schedule,
};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    version,
    about = "Bounded parallel job-shop and flexible job-shop scheduling"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Validate a problem JSON without running a scheduling search.
    Validate { problem: PathBuf },
    /// Solve a problem JSON file. Use '-' to read the problem from standard input.
    Solve {
        problem: PathBuf,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 10_000)]
        evaluations: u64,
        #[arg(long)]
        time_limit_ms: Option<u64>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long, default_value_t = 8)]
        restarts: usize,
        #[arg(long, value_enum, default_value_t = CliObjective::Makespan)]
        objective: CliObjective,
        #[arg(long)]
        initial_genome: Option<PathBuf>,
        #[arg(long)]
        initial_schedule: Option<PathBuf>,
        #[arg(long, short)]
        output: Option<PathBuf>,
        #[arg(long)]
        pretty: bool,
    },
    /// Independently validate a schedule JSON or a result containing 'schedule'.
    Check { problem: PathBuf, schedule: PathBuf },
    /// Generate reproducible synthetic chain jobs.
    Generate {
        #[arg(long, default_value_t = 10)]
        jobs: usize,
        #[arg(long, default_value_t = 5)]
        machines: usize,
        #[arg(long, default_value_t = 5)]
        operations_per_job: usize,
        #[arg(long, default_value_t = 1)]
        alternatives: usize,
        #[arg(long, default_value_t = 1)]
        min_duration: u64,
        #[arg(long, default_value_t = 99)]
        max_duration: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, short)]
        output: Option<PathBuf>,
        #[arg(long)]
        pretty: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum CliObjective {
    Makespan,
    WeightedTardiness,
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        let result = serde_json::json!({"error": error.to_string()});
        eprintln!("{result}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Command::Validate { problem } => {
            let problem: Problem = read_json(&problem, None)?;
            validate_problem(&problem)?;
            write_json(
                &serde_json::json!({"valid": true, "operations": problem.operations.len()}),
                None,
                false,
            )?;
        }
        Command::Solve {
            problem,
            seed,
            evaluations,
            time_limit_ms,
            threads,
            restarts,
            objective,
            initial_genome,
            initial_schedule,
            output,
            pretty,
        } => {
            let problem: Problem = read_json(&problem, None)?;
            let options = SolveOptions {
                seed,
                max_evaluations: evaluations,
                time_limit_ms,
                threads: threads.unwrap_or_else(|| SolveOptions::default().threads),
                restarts,
                objective: match objective {
                    CliObjective::Makespan => Objective::Makespan,
                    CliObjective::WeightedTardiness => Objective::WeightedTardiness,
                },
                initial_genome: initial_genome
                    .as_deref()
                    .map(|path| read_json::<Genome>(path, Some("genome")))
                    .transpose()?,
                initial_schedule: initial_schedule
                    .as_deref()
                    .map(|path| read_json::<Schedule>(path, Some("schedule")))
                    .transpose()?,
            };
            write_json(&solve(&problem, &options)?, output.as_deref(), pretty)?;
        }
        Command::Check { problem, schedule } => {
            let problem: Problem = read_json(&problem, None)?;
            let schedule: Schedule = read_json(&schedule, Some("schedule"))?;
            validate_schedule(&problem, &schedule)?;
            write_json(
                &serde_json::json!({"valid": true, "makespan": schedule.makespan, "weighted_tardiness": schedule.weighted_tardiness}),
                None,
                false,
            )?;
        }
        Command::Generate {
            jobs,
            machines,
            operations_per_job,
            alternatives,
            min_duration,
            max_duration,
            seed,
            output,
            pretty,
        } => {
            let problem = generate(&GenerateOptions {
                jobs,
                machines,
                operations_per_job,
                alternatives_per_operation: alternatives,
                min_duration,
                max_duration,
                seed,
            })?;
            write_json(&problem, output.as_deref(), pretty)?;
        }
    }
    Ok(())
}

fn read_json<T: DeserializeOwned>(
    path: &Path,
    wrapper: Option<&str>,
) -> Result<T, Box<dyn std::error::Error>> {
    let mut input = String::new();
    if path == Path::new("-") {
        io::stdin().read_to_string(&mut input)?;
    } else {
        input = std::fs::read_to_string(path)?;
    }
    let mut value: serde_json::Value = serde_json::from_str(&input)?;
    if let Some(wrapper) = wrapper
        && let Some(inner) = value.get(wrapper)
    {
        value = inner.clone();
    }
    Ok(serde_json::from_value(value)?)
}

fn write_json(
    value: &impl Serialize,
    path: Option<&Path>,
    pretty: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut writer: Box<dyn Write> = if let Some(path) = path {
        Box::new(std::fs::File::create(path)?)
    } else {
        Box::new(io::stdout().lock())
    };
    if pretty {
        serde_json::to_writer_pretty(&mut writer, value)?;
    } else {
        serde_json::to_writer(&mut writer, value)?;
    }
    writeln!(writer)?;
    Ok(())
}
