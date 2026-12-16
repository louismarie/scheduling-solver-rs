use crate::inventory::{InventoryChange, InventoryTimeline};
use crate::model::{
    ErrorKind, LowerBounds, Problem, Schedule, SolverError, TimeWindow, checked_add, setup_duration,
};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

pub(crate) struct PreparedProblem<'a> {
    pub problem: &'a Problem,
    pub successors: Vec<Vec<usize>>,
    pub topological: Vec<usize>,
    pub min_durations: Vec<u64>,
    pub remaining: Vec<u64>,
    pub calendars: Vec<Vec<TimeWindow>>,
    pub bounds: LowerBounds,
    pub inventory_changes: Vec<Vec<InventoryChange>>,
    pub inventory_timelines: Vec<InventoryTimeline>,
}

pub fn validate_problem(problem: &Problem) -> Result<(), SolverError> {
    prepare(problem).map(|_| ())
}

pub fn lower_bounds(problem: &Problem) -> Result<LowerBounds, SolverError> {
    Ok(prepare(problem)?.bounds)
}

pub(crate) fn prepare(problem: &Problem) -> Result<PreparedProblem<'_>, SolverError> {
    let invalid = |message| SolverError::new(ErrorKind::InvalidProblem, message);
    let mut inventory_ids = HashSet::new();
    for (index, inventory) in problem.inventories.iter().enumerate() {
        if inventory.id.trim().is_empty() || !inventory_ids.insert(&inventory.id) {
            return Err(invalid(format!(
                "inventory {index} has an empty or duplicate id"
            )));
        }
        if inventory.supplies.iter().any(|supply| supply.quantity == 0) {
            return Err(invalid(format!(
                "inventory {index} has a zero-quantity supply"
            )));
        }
    }
    let inventory_timelines = problem
        .inventories
        .iter()
        .map(InventoryTimeline::new)
        .collect::<Result<Vec<_>, _>>()?;
    let mut resource_ids = HashSet::new();
    for (index, resource) in problem.resources.iter().enumerate() {
        if resource.id.trim().is_empty()
            || !resource_ids.insert(&resource.id)
            || resource.capacity == 0
        {
            return Err(invalid(format!(
                "resource {index} has an empty or duplicate id or zero capacity"
            )));
        }
    }
    let mut machine_ids = HashSet::new();
    let mut calendars = Vec::with_capacity(problem.machines.len());
    for (index, machine) in problem.machines.iter().enumerate() {
        if machine.id.trim().is_empty() || !machine_ids.insert(&machine.id) {
            return Err(invalid(format!(
                "machine {index} has an empty or duplicate id"
            )));
        }
        let mut calendar = machine.unavailable.clone();
        calendar.sort_unstable_by_key(|window| (window.start, window.end));
        for (window_index, window) in calendar.iter().enumerate() {
            if window.start >= window.end {
                return Err(invalid(format!(
                    "machine {index} has an empty calendar window"
                )));
            }
            if window_index > 0 && calendar[window_index - 1].end > window.start {
                return Err(invalid(format!(
                    "machine {index} has overlapping calendar windows"
                )));
            }
        }
        let mut transitions = HashSet::new();
        for setup in &machine.setup_times {
            if setup.to.is_empty()
                || setup.from.as_ref().is_some_and(String::is_empty)
                || !transitions.insert((&setup.from, &setup.to))
            {
                return Err(invalid(format!(
                    "machine {index} has an empty or duplicate setup transition"
                )));
            }
        }
        calendars.push(calendar);
    }
    let count = problem.operations.len();
    let mut inventory_changes = Vec::with_capacity(count);
    let mut ids = HashSet::new();
    let mut indegrees = vec![0; count];
    let mut successors = vec![Vec::new(); count];
    let mut min_durations = Vec::with_capacity(count);
    let mut total_work = 0_u128;
    let mut mandatory_work = vec![0_u128; problem.machines.len()];
    let mut resource_work = vec![0_u128; problem.resources.len()];
    for (index, operation) in problem.operations.iter().enumerate() {
        if operation.id.trim().is_empty() || !ids.insert(&operation.id) {
            return Err(invalid(format!(
                "operation {index} has an empty or duplicate id"
            )));
        }
        if operation.family.as_ref().is_some_and(String::is_empty) {
            return Err(invalid(format!("operation {index} has an empty family")));
        }
        if operation.alternatives.is_empty() {
            return Err(invalid(format!(
                "operation {index} has no machine alternative"
            )));
        }
        let mut machines = HashSet::new();
        let mut minimum = u64::MAX;
        for alternative in &operation.alternatives {
            if alternative.machine >= problem.machines.len() || alternative.duration == 0 {
                return Err(invalid(format!(
                    "operation {index} has an invalid machine or zero duration"
                )));
            }
            if !machines.insert(alternative.machine) {
                return Err(invalid(format!(
                    "operation {index} repeats a machine alternative"
                )));
            }
            minimum = minimum.min(alternative.duration);
        }
        min_durations.push(minimum);
        let mut changes = BTreeMap::new();
        for (is_input, usages) in [(true, &operation.inputs), (false, &operation.outputs)] {
            let mut inventories = HashSet::new();
            for usage in usages {
                if usage.inventory >= problem.inventories.len()
                    || usage.quantity == 0
                    || !inventories.insert(usage.inventory)
                {
                    return Err(invalid(format!(
                        "operation {index} has an unknown, duplicate or zero-quantity inventory use"
                    )));
                }
                let change = changes.entry(usage.inventory).or_insert(InventoryChange {
                    inventory: usage.inventory,
                    input: 0,
                    output: 0,
                });
                if is_input {
                    change.input = usage.quantity;
                } else {
                    change.output = usage.quantity;
                }
            }
        }
        inventory_changes.push(changes.into_values().collect());
        let mut resources = HashSet::new();
        for usage in &operation.resources {
            let Some(resource) = problem.resources.get(usage.resource) else {
                return Err(invalid(format!(
                    "operation {index} uses an unknown resource"
                )));
            };
            if usage.amount == 0
                || usage.amount > resource.capacity
                || !resources.insert(usage.resource)
            {
                return Err(invalid(format!(
                    "operation {index} has zero, duplicate or excessive resource demand"
                )));
            }
            let work = u128::from(minimum) * u128::from(usage.amount);
            resource_work[usage.resource] = resource_work[usage.resource]
                .checked_add(work)
                .ok_or_else(SolverError::overflow)?;
        }
        total_work += u128::from(minimum);
        if operation.alternatives.len() == 1 {
            mandatory_work[operation.alternatives[0].machine] += u128::from(minimum);
        }
        let mut predecessors = HashSet::new();
        for &predecessor in &operation.predecessors {
            if predecessor >= count || predecessor == index || !predecessors.insert(predecessor) {
                return Err(invalid(format!(
                    "operation {index} has an invalid or duplicate predecessor"
                )));
            }
            successors[predecessor].push(index);
        }
        indegrees[index] = operation.predecessors.len();
    }
    let mut queue: VecDeque<_> = indegrees
        .iter()
        .enumerate()
        .filter_map(|(index, &degree)| (degree == 0).then_some(index))
        .collect();
    let mut topological = Vec::with_capacity(count);
    while let Some(index) = queue.pop_front() {
        topological.push(index);
        for &successor in &successors[index] {
            indegrees[successor] -= 1;
            if indegrees[successor] == 0 {
                queue.push_back(successor);
            }
        }
    }
    if topological.len() != count {
        return Err(invalid("precedence graph contains a cycle".to_owned()));
    }
    let mut earliest = vec![0; count];
    let mut remaining = vec![0; count];
    let mut bound = LowerBounds::default();
    let mut tardiness = 0_u128;
    for &index in &topological {
        let operation = &problem.operations[index];
        let mut start = operation.release;
        for &predecessor in &operation.predecessors {
            start = start.max(earliest[predecessor]);
        }
        earliest[index] = checked_add(start, min_durations[index])?;
        bound.makespan = bound.makespan.max(earliest[index]);
        if let Some(due) = operation.due {
            tardiness = tardiness
                .checked_add(
                    u128::from(earliest[index].saturating_sub(due)) * u128::from(operation.weight),
                )
                .ok_or_else(SolverError::overflow)?;
        }
    }
    bound.weighted_tardiness = u64::try_from(tardiness).map_err(|_| SolverError::overflow())?;
    for &index in topological.iter().rev() {
        let after = successors[index]
            .iter()
            .map(|&successor| remaining[successor])
            .max()
            .unwrap_or(0);
        remaining[index] = checked_add(min_durations[index], after)?;
    }
    for work in mandatory_work {
        let work = u64::try_from(work).map_err(|_| SolverError::overflow())?;
        bound.makespan = bound.makespan.max(work);
    }
    for (index, work) in resource_work.into_iter().enumerate() {
        let bound_for_resource = work.div_ceil(u128::from(problem.resources[index].capacity));
        bound.makespan = bound
            .makespan
            .max(u64::try_from(bound_for_resource).map_err(|_| SolverError::overflow())?);
    }
    if !problem.machines.is_empty() {
        let average = total_work.div_ceil(problem.machines.len() as u128);
        bound.makespan = bound
            .makespan
            .max(u64::try_from(average).map_err(|_| SolverError::overflow())?);
    }
    Ok(PreparedProblem {
        problem,
        successors,
        topological,
        min_durations,
        remaining,
        calendars,
        bounds: bound,
        inventory_changes,
        inventory_timelines,
    })
}

/// Verify every modeled constraint independently of the search and decoder.
/// Supplied objective totals must equal the totals recomputed from the entries.
pub fn validate_schedule(problem: &Problem, schedule: &Schedule) -> Result<(), SolverError> {
    validate_problem(problem)?;
    let invalid = |message| SolverError::new(ErrorKind::InvalidSchedule, message);
    if schedule.operations.len() != problem.operations.len() {
        return Err(invalid(
            "schedule operation count differs from the problem".to_owned(),
        ));
    }
    let mut entries = vec![None; problem.operations.len()];
    let mut machine_entries = vec![Vec::new(); problem.machines.len()];
    let mut resource_events = vec![Vec::new(); problem.resources.len()];
    let mut inventory_events =
        vec![BTreeMap::<u64, (u128, u128)>::new(); problem.inventories.len()];
    for (index, inventory) in problem.inventories.iter().enumerate() {
        for supply in &inventory.supplies {
            let event = inventory_events[index].entry(supply.at).or_default();
            event.0 = event
                .0
                .checked_add(u128::from(supply.quantity))
                .ok_or_else(SolverError::overflow)?;
        }
    }
    for entry in &schedule.operations {
        if entry.operation >= entries.len() || entry.machine >= machine_entries.len() {
            return Err(invalid(
                "schedule contains an unknown operation or machine".to_owned(),
            ));
        }
        if entries[entry.operation].replace(entry).is_some() {
            return Err(invalid(format!(
                "operation {} occurs more than once",
                entry.operation
            )));
        }
        let operation = &problem.operations[entry.operation];
        let alternative = operation
            .alternatives
            .iter()
            .find(|alternative| alternative.machine == entry.machine);
        let Some(alternative) = alternative else {
            return Err(invalid(format!(
                "operation {} uses an ineligible machine",
                entry.operation
            )));
        };
        if entry.setup_start > entry.start
            || checked_add(entry.start, alternative.duration)? != entry.end
        {
            return Err(invalid(format!(
                "operation {} has invalid timestamps or duration",
                entry.operation
            )));
        }
        if entry.setup_start < operation.release {
            return Err(invalid(format!(
                "operation {} violates its release",
                entry.operation
            )));
        }
        machine_entries[entry.machine].push(entry);
        for usage in &operation.resources {
            resource_events[usage.resource].push((entry.start, true, usage.amount));
            resource_events[usage.resource].push((entry.end, false, usage.amount));
        }
        for usage in &operation.inputs {
            let event = inventory_events[usage.inventory]
                .entry(entry.start)
                .or_default();
            event.1 = event
                .1
                .checked_add(u128::from(usage.quantity))
                .ok_or_else(SolverError::overflow)?;
        }
        for usage in &operation.outputs {
            let event = inventory_events[usage.inventory]
                .entry(entry.end)
                .or_default();
            event.0 = event
                .0
                .checked_add(u128::from(usage.quantity))
                .ok_or_else(SolverError::overflow)?;
        }
    }
    let mut makespan = 0;
    let mut tardiness = 0_u128;
    for (index, entry) in entries.iter().enumerate() {
        let Some(entry) = entry else {
            return Err(invalid(format!("operation {index} is missing")));
        };
        let operation = &problem.operations[index];
        for &predecessor in &operation.predecessors {
            let Some(previous) = entries[predecessor] else {
                return Err(invalid(format!("predecessor {predecessor} is missing")));
            };
            if previous.end > entry.setup_start {
                return Err(invalid(format!("operation {index} violates precedence")));
            }
        }
        makespan = makespan.max(entry.end);
        if let Some(due) = operation.due {
            tardiness = tardiness
                .checked_add(
                    u128::from(entry.end.saturating_sub(due)) * u128::from(operation.weight),
                )
                .ok_or_else(SolverError::overflow)?;
        }
    }
    for (machine_index, entries) in machine_entries.iter_mut().enumerate() {
        entries.sort_unstable_by_key(|entry| (entry.setup_start, entry.end, entry.operation));
        let machine = &problem.machines[machine_index];
        let mut previous_end = 0;
        let mut previous_family = None;
        for entry in entries.iter() {
            if entry.setup_start < previous_end {
                return Err(invalid(format!(
                    "machine {machine_index} has overlapping operations"
                )));
            }
            let operation = &problem.operations[entry.operation];
            let setup = setup_duration(machine, previous_family, operation.family.as_deref());
            if checked_add(entry.setup_start, setup)? != entry.start {
                return Err(invalid(format!(
                    "operation {} has an incorrect setup duration",
                    entry.operation
                )));
            }
            if machine
                .unavailable
                .iter()
                .any(|window| entry.setup_start < window.end && entry.end > window.start)
            {
                return Err(invalid(format!(
                    "operation {} overlaps machine unavailability",
                    entry.operation
                )));
            }
            previous_end = entry.end;
            previous_family = operation.family.as_deref();
        }
    }
    for (resource_index, events) in resource_events.iter_mut().enumerate() {
        // Ends precede starts at the same timestamp for half-open intervals.
        events.sort_unstable_by_key(|&(time, starts, _)| (time, starts));
        let mut load = 0_u64;
        let capacity = problem.resources[resource_index].capacity;
        for &(_, starts, amount) in events.iter() {
            load = if starts {
                if amount > capacity - load {
                    return Err(invalid(format!(
                        "resource {resource_index} exceeds its capacity"
                    )));
                }
                load + amount
            } else {
                load.checked_sub(amount).ok_or_else(SolverError::overflow)?
            };
        }
    }
    let tardiness = u64::try_from(tardiness).map_err(|_| SolverError::overflow())?;
    for (index, events) in inventory_events.into_iter().enumerate() {
        let mut stock = u128::from(problem.inventories[index].initial);
        for (_, (credits, debits)) in events {
            stock = if credits >= debits {
                stock
                    .checked_add(credits - debits)
                    .ok_or_else(SolverError::overflow)?
            } else {
                stock
                    .checked_sub(debits - credits)
                    .ok_or_else(|| invalid(format!("inventory {index} has negative stock")))?
            };
        }
    }
    if makespan != schedule.makespan || tardiness != schedule.weighted_tardiness {
        return Err(invalid(
            "schedule objective totals do not match its entries".to_owned(),
        ));
    }
    Ok(())
}

pub(crate) fn schedule_totals(
    problem: &Problem,
    schedule: &mut Schedule,
) -> Result<(), SolverError> {
    let mut tardiness = 0_u128;
    schedule.makespan = 0;
    for entry in &schedule.operations {
        schedule.makespan = schedule.makespan.max(entry.end);
        let operation = &problem.operations[entry.operation];
        if let Some(due) = operation.due {
            tardiness = tardiness
                .checked_add(
                    u128::from(entry.end.saturating_sub(due)) * u128::from(operation.weight),
                )
                .ok_or_else(SolverError::overflow)?;
        }
    }
    schedule.weighted_tardiness = u64::try_from(tardiness).map_err(|_| SolverError::overflow())?;
    Ok(())
}

pub(crate) fn ready_set(
    prepared: &PreparedProblem<'_>,
    priorities: &[u64],
) -> BTreeSet<(u64, usize)> {
    prepared
        .problem
        .operations
        .iter()
        .enumerate()
        .filter_map(|(index, operation)| {
            operation
                .predecessors
                .is_empty()
                .then_some((priorities[index], index))
        })
        .collect()
}
