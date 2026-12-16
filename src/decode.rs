use crate::inventory::{Availability, InventoryChange, InventoryTimeline};
use crate::model::{
    ErrorKind, Problem, ResourceUse, Schedule, ScheduledOperation, SolverError, TimeWindow,
    checked_add, setup_duration,
};
use crate::resource::ResourceTimeline;
use crate::validate::{PreparedProblem, prepare, ready_set, schedule_totals, validate_schedule};
use serde::{Deserialize, Serialize};

/// Lower keys dispatch first among precedence-ready operations. Ties use the
/// operation index. Machine genes select `alternatives[gene % alternatives.len()]`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
pub struct Genome {
    pub priorities: Vec<u64>,
    pub machine_choices: Vec<usize>,
}

pub fn decode(problem: &Problem, genome: &Genome) -> Result<Schedule, SolverError> {
    let prepared = prepare(problem)?;
    decode_prepared(&prepared, genome)
}

/// Convert an independently validated schedule into a search seed. The genome
/// does not retain intentional idle time or the complete machine sequence.
/// Decoding can improve or worsen it, especially with non-triangular setups.
/// Keep the original schedule separately when preserving an incumbent matters.
pub fn genome_from_schedule(problem: &Problem, schedule: &Schedule) -> Result<Genome, SolverError> {
    validate_schedule(problem, schedule)?;
    let mut genome = Genome {
        priorities: vec![0; problem.operations.len()],
        machine_choices: vec![0; problem.operations.len()],
    };
    let mut ordered: Vec<_> = schedule.operations.iter().collect();
    ordered.sort_unstable_by_key(|entry| (entry.setup_start, entry.operation));
    for (rank, entry) in ordered.into_iter().enumerate() {
        genome.priorities[entry.operation] = rank as u64;
        let Some(choice) = problem.operations[entry.operation]
            .alternatives
            .iter()
            .position(|alternative| alternative.machine == entry.machine)
        else {
            return Err(SolverError::new(
                ErrorKind::InvalidSchedule,
                "ineligible machine in seed",
            ));
        };
        genome.machine_choices[entry.operation] = choice;
    }
    Ok(genome)
}

pub(crate) fn decode_prepared(
    prepared: &PreparedProblem<'_>,
    genome: &Genome,
) -> Result<Schedule, SolverError> {
    let problem = prepared.problem;
    let count = problem.operations.len();
    if genome.priorities.len() != count || genome.machine_choices.len() != count {
        return Err(SolverError::new(
            ErrorKind::InvalidGenome,
            "priority and machine gene counts must equal the operation count",
        ));
    }
    let mut ready = ready_set(prepared, &genome.priorities);
    let mut indegrees: Vec<_> = problem
        .operations
        .iter()
        .map(|operation| operation.predecessors.len())
        .collect();
    let mut machines: Vec<Vec<usize>> = vec![Vec::new(); problem.machines.len()];
    let mut resources: Vec<_> = problem
        .resources
        .iter()
        .map(|resource| ResourceTimeline::new(resource.capacity))
        .collect();
    let mut inventories = prepared.inventory_timelines.clone();
    let mut deferred = Vec::new();
    let mut schedule = Schedule {
        operations: vec![
            ScheduledOperation {
                operation: 0,
                machine: 0,
                setup_start: 0,
                start: 0,
                end: 0,
            };
            count
        ],
        makespan: 0,
        weighted_tardiness: 0,
    };
    while let Some((priority, index)) = ready.pop_first() {
        let operation = &problem.operations[index];
        let alternative =
            &operation.alternatives[genome.machine_choices[index] % operation.alternatives.len()];
        let machine = &problem.machines[alternative.machine];
        let calendar = &prepared.calendars[alternative.machine];
        let sequence = &mut machines[alternative.machine];
        let earliest = operation
            .predecessors
            .iter()
            .map(|&predecessor| schedule.operations[predecessor].end)
            .fold(operation.release, u64::max);
        let mut placed = None;
        for gap in 0..=sequence.len() {
            let previous = gap
                .checked_sub(1)
                .map(|previous| &schedule.operations[sequence[previous]]);
            let previous_end = previous.map_or(0, |entry| entry.end);
            let previous_family =
                previous.and_then(|entry| problem.operations[entry.operation].family.as_deref());
            let setup = setup_duration(machine, previous_family, operation.family.as_deref());
            let Some(length) = setup.checked_add(alternative.duration) else {
                continue;
            };
            let next_index = sequence.get(gap).copied();
            let (limit, next_setup_start) = if let Some(next_index) = next_index {
                let next_entry = &schedule.operations[next_index];
                let next = &problem.operations[next_index];
                let next_setup =
                    setup_duration(machine, operation.family.as_deref(), next.family.as_deref());
                let Some(next_start) = next_entry.start.checked_sub(next_setup) else {
                    continue;
                };
                let next_ready = next
                    .predecessors
                    .iter()
                    .map(|&predecessor| schedule.operations[predecessor].end)
                    .fold(next.release, u64::max);
                if next_start < next_ready
                    || overlaps_calendar(calendar, next_start, next_entry.end)
                {
                    continue;
                }
                (next_start, Some(next_start))
            } else {
                (u64::MAX, None)
            };
            let setup_start = if !prepared.inventory_changes[index].is_empty() {
                first_inventory_slot(
                    &OperationAvailability {
                        resources: &resources,
                        usages: &operation.resources,
                        inventories: &inventories,
                        changes: &prepared.inventory_changes[index],
                    },
                    calendar,
                    earliest.max(previous_end),
                    setup,
                    length,
                    limit,
                )?
            } else if operation.resources.is_empty() {
                first_slot(calendar, earliest.max(previous_end), length, limit)
            } else {
                first_resource_slot(
                    &resources,
                    &operation.resources,
                    calendar,
                    earliest.max(previous_end),
                    setup,
                    length,
                    limit,
                )?
            };
            let Some(setup_start) = setup_start else {
                continue;
            };
            let start = checked_add(setup_start, setup)?;
            let end = checked_add(start, alternative.duration)?;
            placed = Some((
                gap,
                setup_start,
                start,
                end,
                next_index.zip(next_setup_start),
            ));
            break;
        }
        let Some((gap, setup_start, start, end, next)) = placed else {
            if !operation.inputs.is_empty() {
                deferred.push((priority, index));
                continue;
            }
            return Err(SolverError::new(
                ErrorKind::Overflow,
                format!("operation {index} cannot fit in the u64 time horizon"),
            ));
        };
        if let Some((next_index, next_start)) = next {
            schedule.operations[next_index].setup_start = next_start;
        }
        schedule.operations[index] = ScheduledOperation {
            operation: index,
            machine: alternative.machine,
            setup_start,
            start,
            end,
        };
        sequence.insert(gap, index);
        for usage in &operation.resources {
            resources[usage.resource].reserve(start, end, usage.amount)?;
        }
        for change in &prepared.inventory_changes[index] {
            inventories[change.inventory].reserve(start, end, change.input, change.output)?;
        }
        for &successor in &prepared.successors[index] {
            indegrees[successor] -= 1;
            if indegrees[successor] == 0 {
                ready.insert((genome.priorities[successor], successor));
            }
        }
        ready.extend(deferred.drain(..));
    }
    if !deferred.is_empty() {
        return Err(SolverError::new(
            ErrorKind::NoSchedule,
            "no ready operation can be placed with the current inventory reservations; this does not prove infeasibility",
        ));
    }
    schedule_totals(problem, &mut schedule)?;
    Ok(schedule)
}

struct OperationAvailability<'a> {
    resources: &'a [ResourceTimeline],
    usages: &'a [ResourceUse],
    inventories: &'a [InventoryTimeline],
    changes: &'a [InventoryChange],
}

fn first_inventory_slot(
    availability: &OperationAvailability<'_>,
    calendar: &[TimeWindow],
    mut earliest: u64,
    setup: u64,
    length: u64,
    limit: u64,
) -> Result<Option<u64>, SolverError> {
    loop {
        let candidate = if availability.usages.is_empty() {
            first_slot(calendar, earliest, length, limit)
        } else {
            first_resource_slot(
                availability.resources,
                availability.usages,
                calendar,
                earliest,
                setup,
                length,
                limit,
            )?
        };
        let Some(setup_start) = candidate else {
            return Ok(None);
        };
        let start = checked_add(setup_start, setup)?;
        let end = checked_add(setup_start, length)?;
        let mut wait_until = None;
        for change in availability.changes {
            match availability.inventories[change.inventory].availability(
                start,
                end,
                change.input,
                change.output,
            ) {
                Availability::Ready => {}
                Availability::At(time) => {
                    wait_until = Some(wait_until.map_or(time, |current: u64| current.max(time)));
                }
                Availability::Unavailable => {
                    return Ok(None);
                }
            }
        }
        let Some(until) = wait_until else {
            return Ok(Some(setup_start));
        };
        let Some(next) = until.checked_sub(setup).filter(|&next| next > setup_start) else {
            return Err(SolverError::new(
                ErrorKind::NoSchedule,
                "inventory search did not advance",
            ));
        };
        earliest = next;
    }
}

fn first_resource_slot(
    resources: &[ResourceTimeline],
    usages: &[ResourceUse],
    calendar: &[TimeWindow],
    mut earliest: u64,
    setup: u64,
    length: u64,
    limit: u64,
) -> Result<Option<u64>, SolverError> {
    while let Some(setup_start) = first_slot(calendar, earliest, length, limit) {
        let start = checked_add(setup_start, setup)?;
        let end = checked_add(setup_start, length)?;
        let mut blocked_until = None;
        for usage in usages {
            if let Some(until) =
                resources[usage.resource].first_conflict_end(start, end, usage.amount)?
            {
                blocked_until =
                    Some(blocked_until.map_or(until, |current: u64| current.max(until)));
            }
        }
        let Some(until) = blocked_until else {
            return Ok(Some(setup_start));
        };
        let Some(next) = until.checked_sub(setup).filter(|&next| next > setup_start) else {
            return Err(SolverError::new(
                ErrorKind::NoSchedule,
                "resource search did not advance",
            ));
        };
        earliest = next;
    }
    Ok(None)
}

fn first_slot(calendar: &[TimeWindow], mut start: u64, length: u64, limit: u64) -> Option<u64> {
    for window in calendar {
        if window.end <= start {
            continue;
        }
        let end = start.checked_add(length)?;
        if end > limit {
            return None;
        }
        if end <= window.start {
            return Some(start);
        }
        start = window.end;
    }
    start
        .checked_add(length)
        .filter(|&end| end <= limit)
        .map(|_| start)
}

fn overlaps_calendar(calendar: &[TimeWindow], start: u64, end: u64) -> bool {
    calendar
        .iter()
        .any(|window| start < window.end && end > window.start)
}
