use crate::model::{ErrorKind, Inventory, SolverError, Time};
use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};

#[derive(Clone, Copy)]
pub(crate) struct InventoryChange {
    pub inventory: usize,
    pub input: u64,
    pub output: u64,
}

pub(crate) enum Availability {
    Ready,
    At(Time),
    Unavailable,
}

/// Stock after all existing events at each breakpoint. Candidate reservations
/// must preserve the balances of operations already placed in the future.
#[derive(Clone)]
pub(crate) struct InventoryTimeline {
    initial: u128,
    points: BTreeMap<Time, u128>,
}

impl InventoryTimeline {
    pub fn new(inventory: &Inventory) -> Result<Self, SolverError> {
        let mut supplies: BTreeMap<Time, u128> = BTreeMap::new();
        for supply in &inventory.supplies {
            let quantity = supplies.entry(supply.at).or_default();
            *quantity = quantity
                .checked_add(u128::from(supply.quantity))
                .ok_or_else(SolverError::overflow)?;
        }
        let initial = u128::from(inventory.initial);
        let mut level = initial;
        let mut points = BTreeMap::new();
        for (at, quantity) in supplies {
            level = level
                .checked_add(quantity)
                .ok_or_else(SolverError::overflow)?;
            points.insert(at, level);
        }
        Ok(Self { initial, points })
    }

    fn level_at(&self, time: Time) -> u128 {
        self.points
            .range(..=time)
            .next_back()
            .map_or(self.initial, |(_, &level)| level)
    }

    pub fn availability(&self, start: Time, end: Time, input: u64, output: u64) -> Availability {
        let input = u128::from(input);
        let debit = input.saturating_sub(u128::from(output));
        let level = self.level_at(start);
        let mut wait_until = None;
        if debit > 0 {
            let mut short = level < debit;
            for (&time, &level) in self.points.range((Excluded(start), Unbounded)) {
                if level < debit {
                    short = true;
                } else if short {
                    wait_until = Some(time);
                    short = false;
                }
            }
            if short {
                return Availability::Unavailable;
            }
        }
        let mut short = level < input;
        for (&time, &level) in self.points.range((Excluded(start), Unbounded)) {
            if short {
                if level >= input {
                    wait_until = Some(wait_until.map_or(time, |current: Time| current.max(time)));
                    short = false;
                    break;
                }
            } else {
                if time >= end {
                    break;
                }
                short = level < input;
            }
        }
        if short {
            return Availability::Unavailable;
        }
        wait_until.map_or(Availability::Ready, Availability::At)
    }

    pub fn reserve(
        &mut self,
        start: Time,
        end: Time,
        input: u64,
        output: u64,
    ) -> Result<(), SolverError> {
        let start_level = self.level_at(start);
        let end_level = self.level_at(end);
        self.points.entry(start).or_insert(start_level);
        self.points.entry(end).or_insert(end_level);
        for (_, level) in self.points.range_mut(start..end) {
            *level = level.checked_sub(u128::from(input)).ok_or_else(|| {
                SolverError::new(
                    ErrorKind::NoSchedule,
                    "inventory exhausted during processing",
                )
            })?;
        }
        if input != output {
            for (_, level) in self.points.range_mut(end..) {
                *level = if output > input {
                    level
                        .checked_add(u128::from(output - input))
                        .ok_or_else(SolverError::overflow)?
                } else {
                    level
                        .checked_sub(u128::from(input - output))
                        .ok_or_else(|| {
                            SolverError::new(
                                ErrorKind::NoSchedule,
                                "inventory reserved by a future consumer",
                            )
                        })?
                };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Availability, InventoryTimeline};
    use crate::search::Random;

    #[test]
    fn availability_matches_exhaustive_balance_checks_on_stock_curves() {
        for seed in 0..100 {
            let mut random = Random::new(seed);
            let levels: Vec<_> = (0..=8).map(|_| random.usize(7) as u128).collect();
            let timeline = InventoryTimeline {
                initial: levels[0],
                points: (1..=8).map(|time| (time as u64, levels[time])).collect(),
            };
            for input in 0..=6_u64 {
                for output in 0..=6_u64 {
                    for duration in 1..=4_u64 {
                        for earliest in 0..=8_u64 {
                            let expected = (earliest..=8).find(|&start| {
                                (start..=20).all(|time| {
                                    let existing = levels[(time as usize).min(8)] as i128;
                                    let credit = if time >= start + duration {
                                        i128::from(output)
                                    } else {
                                        0
                                    };
                                    existing - i128::from(input) + credit >= 0
                                })
                            });
                            let mut actual = None;
                            let mut start = earliest;
                            for _ in 0..=9 {
                                match timeline.availability(start, start + duration, input, output)
                                {
                                    Availability::Ready => {
                                        actual = Some(start);
                                        break;
                                    }
                                    Availability::At(next) => {
                                        assert!(next > start);
                                        start = next;
                                    }
                                    Availability::Unavailable => break,
                                }
                            }
                            assert_eq!(
                                actual, expected,
                                "seed {seed}, input {input}, output {output}, duration {duration}, earliest {earliest}"
                            );
                        }
                    }
                }
            }
        }
    }
}
