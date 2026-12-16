use serde::{Deserialize, Serialize};

pub type Time = u64;

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Problem {
    pub machines: Vec<Machine>,
    pub operations: Vec<Operation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resources: Vec<Resource>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inventories: Vec<Inventory>,
}

/// Stock credits and debits at the same timestamp are aggregated. There is no
/// stock ceiling. Inputs are consumed at processing start and outputs at end.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Inventory {
    pub id: String,
    pub initial: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supplies: Vec<Supply>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Supply {
    pub at: Time,
    pub quantity: u64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct InventoryUse {
    pub inventory: usize,
    pub quantity: u64,
}

/// A renewable pool shared by all machines. Capacity is consumed only while
/// an operation processes, during `[start, end)`. Setup consumes no capacity.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Resource {
    pub id: String,
    pub capacity: u64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ResourceUse {
    pub resource: usize,
    pub amount: u64,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Machine {
    pub id: String,
    #[serde(default)]
    pub unavailable: Vec<TimeWindow>,
    #[serde(default)]
    pub setup_times: Vec<SetupTime>,
}

/// A half-open interval `[start, end)` during which a machine cannot work.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TimeWindow {
    pub start: Time,
    pub end: Time,
}

/// A missing transition has zero duration. `from: None` applies before the first
/// operation and after an operation without a family. A calendar break does not
/// reset the machine's family.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SetupTime {
    pub from: Option<String>,
    pub to: String,
    pub duration: Time,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Operation {
    pub id: String,
    pub alternatives: Vec<Alternative>,
    #[serde(default)]
    pub predecessors: Vec<usize>,
    #[serde(default)]
    pub release: Time,
    #[serde(default)]
    pub due: Option<Time>,
    #[serde(default = "default_weight")]
    pub weight: u64,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resources: Vec<ResourceUse>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<InventoryUse>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<InventoryUse>,
}

fn default_weight() -> u64 {
    1
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Alternative {
    pub machine: usize,
    pub duration: Time,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Schedule {
    pub operations: Vec<ScheduledOperation>,
    pub makespan: Time,
    pub weighted_tardiness: u64,
}

/// Setup and processing occupy `[setup_start, end)` without interruption.
/// Release and precedence constraints apply to `setup_start`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ScheduledOperation {
    pub operation: usize,
    pub machine: usize,
    pub setup_start: Time,
    pub start: Time,
    pub end: Time,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    #[default]
    Makespan,
    /// Sum over all operations with a due date, with makespan as a tie-breaker.
    WeightedTardiness,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Score {
    pub primary: u64,
    pub secondary: u64,
}

impl Objective {
    pub fn score(self, schedule: &Schedule) -> Score {
        match self {
            Self::Makespan => Score {
                primary: schedule.makespan,
                secondary: 0,
            },
            Self::WeightedTardiness => Score {
                primary: schedule.weighted_tardiness,
                secondary: schedule.makespan,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct LowerBounds {
    pub makespan: Time,
    pub weighted_tardiness: u64,
}

impl LowerBounds {
    pub fn proves(self, objective: Objective, schedule: &Schedule) -> bool {
        self.makespan == schedule.makespan
            && (objective == Objective::Makespan
                || self.weighted_tardiness == schedule.weighted_tardiness)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    InvalidProblem,
    InvalidGenome,
    InvalidSchedule,
    InvalidOptions,
    Overflow,
    NoSchedule,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct SolverError {
    pub kind: ErrorKind,
    pub message: String,
}

impl SolverError {
    pub(crate) fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub(crate) fn overflow() -> Self {
        Self::new(
            ErrorKind::Overflow,
            "time or objective exceeds u64 capacity",
        )
    }
}

pub(crate) fn checked_add(left: u64, right: u64) -> Result<u64, SolverError> {
    left.checked_add(right).ok_or_else(SolverError::overflow)
}

pub(crate) fn setup_duration(machine: &Machine, from: Option<&str>, to: Option<&str>) -> u64 {
    let Some(to) = to else {
        return 0;
    };
    machine
        .setup_times
        .iter()
        .find(|setup| setup.from.as_deref() == from && setup.to == to)
        .map_or(0, |setup| setup.duration)
}
