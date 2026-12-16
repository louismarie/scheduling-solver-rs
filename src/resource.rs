use crate::model::{ErrorKind, SolverError, Time};
use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};

/// Load beginning at each breakpoint. Every reservation retains its closing
/// breakpoint, so a blocked interval always has a finite end to advance to.
pub(crate) struct ResourceTimeline {
    capacity: u64,
    points: BTreeMap<Time, u64>,
}

impl ResourceTimeline {
    pub fn new(capacity: u64) -> Self {
        Self {
            capacity,
            points: BTreeMap::new(),
        }
    }

    fn load_at(&self, time: Time) -> u64 {
        self.points
            .range(..=time)
            .next_back()
            .map_or(0, |(_, &load)| load)
    }

    /// Return the end of the first existing overload segment intersected by
    /// `[start, end)`. Any feasible right-shift must start at or after this end.
    pub fn first_conflict_end(
        &self,
        start: Time,
        end: Time,
        amount: u64,
    ) -> Result<Option<Time>, SolverError> {
        let Some(limit) = self.capacity.checked_sub(amount) else {
            return Err(SolverError::new(
                ErrorKind::InvalidProblem,
                "resource demand exceeds capacity",
            ));
        };
        let mut blocked = self.load_at(start) > limit;
        for (&time, &load) in self.points.range((Excluded(start), Unbounded)) {
            if blocked {
                if load <= limit {
                    return Ok(Some(time));
                }
            } else {
                if time >= end {
                    return Ok(None);
                }
                blocked = load > limit;
            }
        }
        if blocked {
            return Err(SolverError::new(
                ErrorKind::NoSchedule,
                "resource timeline has no closing breakpoint",
            ));
        }
        Ok(None)
    }

    pub fn reserve(&mut self, start: Time, end: Time, amount: u64) -> Result<(), SolverError> {
        let start_load = self.load_at(start);
        let end_load = self.load_at(end);
        self.points.entry(start).or_insert(start_load);
        self.points.entry(end).or_insert(end_load);
        for (_, load) in self.points.range_mut(start..end) {
            *load = load.checked_add(amount).ok_or_else(SolverError::overflow)?;
            if *load > self.capacity {
                return Err(SolverError::new(
                    ErrorKind::NoSchedule,
                    "resource capacity exceeded during decoding",
                ));
            }
        }
        Ok(())
    }
}
