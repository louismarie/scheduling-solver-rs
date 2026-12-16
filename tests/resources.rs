use scheduling_solver::*;

fn operation(index: usize, machine: usize, duration: u64, amount: u64) -> Operation {
    Operation {
        id: format!("o{index}"),
        alternatives: vec![Alternative { machine, duration }],
        predecessors: Vec::new(),
        release: 0,
        due: None,
        weight: 1,
        family: None,
        resources: vec![ResourceUse {
            resource: 0,
            amount,
        }],
        inputs: Vec::new(),
        outputs: Vec::new(),
    }
}

fn problem(capacity: u64, operations: Vec<Operation>) -> Problem {
    let machines = operations
        .iter()
        .flat_map(|operation| &operation.alternatives)
        .map(|alternative| alternative.machine)
        .max()
        .map_or(0, |index| index + 1);
    Problem {
        machines: (0..machines)
            .map(|index| Machine {
                id: format!("m{index}"),
                ..Machine::default()
            })
            .collect(),
        operations,
        resources: vec![Resource {
            id: "pool".into(),
            capacity,
        }],
        inventories: Vec::new(),
    }
}

fn genome(count: usize) -> Genome {
    Genome {
        priorities: (0..count as u64).collect(),
        machine_choices: vec![0; count],
    }
}

#[test]
fn unit_capacity_serializes_processing_across_different_machines() {
    let problem = problem(1, vec![operation(0, 0, 5, 1), operation(1, 1, 3, 1)]);
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[0].start, 0);
    assert_eq!(schedule.operations[1].start, 5);
    assert_eq!(schedule.makespan, 8);
    assert_eq!(lower_bounds(&problem).unwrap().makespan, 8);
    validate_schedule(&problem, &schedule).unwrap();
    let result = solve(
        &problem,
        &SolveOptions {
            threads: 2,
            max_evaluations: 100,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        result.status,
        scheduling_solver::search::SolveStatus::Optimal
    );
}

#[test]
fn capacities_and_demands_allow_partial_concurrency() {
    let problem = problem(
        3,
        vec![
            operation(0, 0, 8, 2),
            operation(1, 1, 4, 1),
            operation(2, 2, 3, 2),
        ],
    );
    let schedule = decode(&problem, &genome(3)).unwrap();
    assert_eq!(schedule.operations[1].start, 0);
    assert_eq!(schedule.operations[2].start, 8);
    assert_eq!(schedule.makespan, 11);
    assert_eq!(lower_bounds(&problem).unwrap().makespan, 9);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn resource_search_uses_gaps_and_all_pools() {
    let mut problem = problem(
        1,
        vec![
            operation(0, 0, 4, 1),
            operation(1, 1, 2, 1),
            operation(2, 2, 3, 1),
        ],
    );
    problem.resources.push(Resource {
        id: "second".into(),
        capacity: 1,
    });
    problem.operations[0].release = 8;
    problem.operations[1].release = 2;
    problem.operations[1].resources = vec![ResourceUse {
        resource: 1,
        amount: 1,
    }];
    problem.operations[2].resources.push(ResourceUse {
        resource: 1,
        amount: 1,
    });
    let schedule = decode(&problem, &genome(3)).unwrap();
    assert_eq!(schedule.operations[0].start, 8);
    assert_eq!(schedule.operations[1].start, 2);
    assert_eq!(schedule.operations[2].start, 4);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn resource_amount_applies_to_the_selected_alternative_duration() {
    let mut problem = problem(1, vec![operation(0, 0, 8, 1), operation(1, 2, 4, 1)]);
    problem.operations[0].alternatives.push(Alternative {
        machine: 1,
        duration: 2,
    });
    let slow = decode(&problem, &genome(2)).unwrap();
    let fast = decode(
        &problem,
        &Genome {
            priorities: vec![0, 1],
            machine_choices: vec![1, 0],
        },
    )
    .unwrap();
    assert_eq!(slow.makespan, 12);
    assert_eq!(fast.makespan, 6);
    assert_eq!(fast.operations[1].start, 2);
    assert_eq!(lower_bounds(&problem).unwrap().makespan, 6);
    validate_schedule(&problem, &fast).unwrap();
}

#[test]
fn setup_can_overlap_resource_use_on_another_machine() {
    let mut problem = problem(1, vec![operation(0, 0, 5, 1), operation(1, 1, 2, 1)]);
    problem.operations[1].family = Some("a".into());
    problem.machines[1].setup_times.push(SetupTime {
        from: None,
        to: "a".into(),
        duration: 3,
    });
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[1].setup_start, 2);
    assert_eq!(schedule.operations[1].start, 5);
    assert_eq!(schedule.operations[1].end, 7);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn resources_combine_with_precedence_release_calendar_and_successor_setup_changes() {
    let mut problem = problem(
        1,
        vec![
            operation(0, 0, 1, 1),
            operation(1, 0, 3, 1),
            operation(2, 1, 2, 1),
            operation(3, 2, 2, 1),
        ],
    );
    problem.operations[0].release = 10;
    problem.operations[0].family = Some("c".into());
    problem.operations[1].family = Some("b".into());
    problem.operations[2].release = 1;
    problem.operations[3].predecessors = vec![1, 2];
    problem.machines[0].setup_times = vec![
        SetupTime {
            from: None,
            to: "c".into(),
            duration: 4,
        },
        SetupTime {
            from: Some("b".into()),
            to: "c".into(),
            duration: 1,
        },
    ];
    problem.machines[2].unavailable = vec![TimeWindow { start: 5, end: 8 }];
    let schedule = decode(&problem, &genome(4)).unwrap();
    assert_eq!(schedule.operations[0].setup_start, 13);
    assert_eq!(schedule.operations[0].start, 14);
    assert_eq!(schedule.operations[1].start, 0);
    assert_eq!(schedule.operations[2].start, 3);
    assert_eq!(schedule.operations[3].start, 8);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn half_open_endpoints_release_capacity_before_new_starts() {
    let mut problem = problem(
        2,
        vec![
            operation(0, 0, 4, 1),
            operation(1, 1, 4, 1),
            operation(2, 2, 3, 2),
        ],
    );
    problem.operations[2].release = 4;
    let schedule = decode(&problem, &genome(3)).unwrap();
    assert_eq!(schedule.operations[2].start, 4);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn independent_validator_rejects_resource_overload_without_machine_overlap() {
    let problem = problem(1, vec![operation(0, 0, 4, 1), operation(1, 1, 4, 1)]);
    let mut invalid = decode(&problem, &genome(2)).unwrap();
    invalid.operations[1].setup_start = 0;
    invalid.operations[1].start = 0;
    invalid.operations[1].end = 4;
    invalid.makespan = 4;
    let error = validate_schedule(&problem, &invalid).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidSchedule);
    assert!(error.message.contains("resource"));
    let options = SolveOptions {
        initial_schedule: Some(invalid),
        max_evaluations: 1,
        threads: 1,
        ..SolveOptions::default()
    };
    assert_eq!(
        solve(&problem, &options).unwrap_err().kind,
        ErrorKind::InvalidSchedule
    );
}

#[test]
fn resource_input_validation_rejects_invalid_pools_and_uses() {
    let valid = problem(2, vec![operation(0, 0, 1, 1)]);
    let mut invalid = valid.clone();
    invalid.resources.push(invalid.resources[0].clone());
    assert!(validate_problem(&invalid).is_err());
    invalid = valid.clone();
    invalid.resources[0].capacity = 0;
    assert!(validate_problem(&invalid).is_err());
    invalid = valid.clone();
    invalid.resources[0].id = " ".into();
    assert!(validate_problem(&invalid).is_err());
    for amount in [0, 3] {
        invalid = valid.clone();
        invalid.operations[0].resources[0].amount = amount;
        assert!(validate_problem(&invalid).is_err());
    }
    invalid = valid.clone();
    invalid.operations[0].resources[0].resource = 1;
    assert!(validate_problem(&invalid).is_err());
    invalid = valid;
    let duplicate = invalid.operations[0].resources[0];
    invalid.operations[0].resources.push(duplicate);
    assert!(validate_problem(&invalid).is_err());
}

#[test]
fn maximum_capacity_and_times_do_not_wrap() {
    let problem = problem(
        u64::MAX,
        vec![operation(0, 0, 1, u64::MAX), operation(1, 1, 1, 1)],
    );
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[1].start, 1);
    validate_schedule(&problem, &schedule).unwrap();
    let mut invalid = schedule;
    invalid.operations[1].setup_start = 0;
    invalid.operations[1].start = 0;
    invalid.operations[1].end = 1;
    invalid.makespan = 1;
    assert_eq!(
        validate_schedule(&problem, &invalid).unwrap_err().kind,
        ErrorKind::InvalidSchedule
    );
    let maximum = crate::problem(u64::MAX, vec![operation(0, 0, u64::MAX, u64::MAX)]);
    let schedule = decode(&maximum, &genome(1)).unwrap();
    assert_eq!(schedule.makespan, u64::MAX);
    assert_eq!(lower_bounds(&maximum).unwrap().makespan, u64::MAX);
    validate_schedule(&maximum, &schedule).unwrap();
    let overflow = crate::problem(1, vec![operation(0, 0, u64::MAX, 1), operation(1, 1, 1, 1)]);
    assert_eq!(
        validate_problem(&overflow).unwrap_err().kind,
        ErrorKind::Overflow
    );
    let overflow = crate::problem(
        u64::MAX,
        (0..3)
            .map(|index| operation(index, index, u64::MAX, u64::MAX))
            .collect(),
    );
    assert_eq!(
        validate_problem(&overflow).unwrap_err().kind,
        ErrorKind::Overflow
    );
}

#[test]
fn resource_blocking_until_the_time_horizon_returns_without_wrapping() {
    let mut problem = problem(1, vec![operation(0, 0, 2, 1), operation(1, 1, 1, 1)]);
    problem.operations[0].release = u64::MAX - 2;
    problem.operations[1].release = u64::MAX - 1;
    validate_problem(&problem).unwrap();
    assert_eq!(
        decode(&problem, &genome(2)).unwrap_err().kind,
        ErrorKind::Overflow
    );
    problem.operations[0].release = u64::MAX - 3;
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[1].start, u64::MAX - 1);
    assert_eq!(schedule.makespan, u64::MAX);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn empty_resources_preserve_existing_json_representation_and_schedules() {
    let mut problem = generate(&GenerateOptions {
        jobs: 3,
        machines: 3,
        operations_per_job: 3,
        ..GenerateOptions::default()
    })
    .unwrap();
    let before = decode(&problem, &genome(9)).unwrap();
    let value = serde_json::to_value(&problem).unwrap();
    assert!(value.get("resources").is_none());
    assert!(
        value["operations"]
            .as_array()
            .unwrap()
            .iter()
            .all(|operation| operation.get("resources").is_none())
    );
    problem.resources.push(Resource {
        id: "unused".into(),
        capacity: 1,
    });
    assert_eq!(decode(&problem, &genome(9)).unwrap(), before);
}

#[test]
fn randomized_resource_calendar_setup_dags_pass_independent_validation() {
    for seed in 0..120 {
        let mut problem = generate(&GenerateOptions {
            jobs: 5,
            machines: 4,
            operations_per_job: 4,
            alternatives_per_operation: 2,
            min_duration: 1,
            max_duration: 8,
            seed,
        })
        .unwrap();
        problem.resources = vec![
            Resource {
                id: "r0".into(),
                capacity: 3,
            },
            Resource {
                id: "r1".into(),
                capacity: 2,
            },
        ];
        for (index, operation) in problem.operations.iter_mut().enumerate() {
            operation.release = (index as u64 + seed) % 9;
            operation.family = Some(format!("f{}", index % 2));
            operation.due = Some(20 + index as u64);
            if index % 3 != 0 {
                operation.resources.push(ResourceUse {
                    resource: 0,
                    amount: 1 + (index as u64 + seed) % 3,
                });
            }
            if index % 4 != 0 {
                operation.resources.push(ResourceUse {
                    resource: 1,
                    amount: 1 + (index as u64 + seed) % 2,
                });
            }
            if index > 4 && index % 3 == 0 && !operation.predecessors.contains(&(index - 4)) {
                operation.predecessors.push(index - 4);
            }
        }
        for machine in &mut problem.machines {
            machine.unavailable = vec![
                TimeWindow { start: 4, end: 7 },
                TimeWindow { start: 25, end: 29 },
            ];
            machine.setup_times = vec![
                SetupTime {
                    from: None,
                    to: "f0".into(),
                    duration: 2,
                },
                SetupTime {
                    from: Some("f0".into()),
                    to: "f1".into(),
                    duration: 3,
                },
                SetupTime {
                    from: Some("f1".into()),
                    to: "f0".into(),
                    duration: 1,
                },
            ];
        }
        let genome = Genome {
            priorities: (0..problem.operations.len())
                .map(|index| (index as u64 * 137 + seed * 31) % 97)
                .collect(),
            machine_choices: (0..problem.operations.len())
                .map(|index| (index + seed as usize) % 2)
                .collect(),
        };
        let schedule = decode(&problem, &genome).unwrap();
        validate_schedule(&problem, &schedule).unwrap();
        let bounds = lower_bounds(&problem).unwrap();
        assert!(bounds.makespan <= schedule.makespan);
        assert!(bounds.weighted_tardiness <= schedule.weighted_tardiness);
        if seed < 8 {
            let result = solve(
                &problem,
                &SolveOptions {
                    seed,
                    threads: 2,
                    restarts: 4,
                    max_evaluations: 200,
                    ..SolveOptions::default()
                },
            )
            .unwrap();
            validate_schedule(&problem, &result.schedule).unwrap();
        }
    }
}

#[test]
fn resource_dispatch_matches_an_independent_discrete_time_oracle() {
    for seed in 0..60_u64 {
        let operations: Vec<_> = (0..16)
            .map(|index| {
                let mut operation = operation(
                    index,
                    index,
                    1 + (index as u64 * 5 + seed) % 7,
                    1 + (index as u64 + seed) % 3,
                );
                operation.release = (index as u64 * 3 + seed) % 11;
                operation.family = Some("f".into());
                if index % 3 == 0 {
                    operation.resources.clear();
                }
                if index % 4 != 0 {
                    operation.resources.push(ResourceUse {
                        resource: 1,
                        amount: 1 + (index as u64 + seed) % 2,
                    });
                }
                if index > 2 && index % 2 == 0 {
                    operation.predecessors.push(index - 3);
                }
                operation
            })
            .collect();
        let mut problem = problem(3, operations);
        problem.resources.push(Resource {
            id: "second".into(),
            capacity: 2,
        });
        for (index, machine) in problem.machines.iter_mut().enumerate() {
            machine.setup_times.push(SetupTime {
                from: None,
                to: "f".into(),
                duration: (index as u64 + seed) % 5,
            });
            machine.unavailable = vec![
                TimeWindow { start: 30, end: 33 },
                TimeWindow { start: 10, end: 13 },
            ];
        }
        let actual = decode(&problem, &genome(16)).unwrap();
        let mut expected: Vec<ScheduledOperation> = Vec::new();
        for (index, operation) in problem.operations.iter().enumerate() {
            let ready = operation
                .predecessors
                .iter()
                .map(|&previous| expected[previous].end)
                .fold(operation.release, u64::max);
            let setup = (index as u64 + seed) % 5;
            let duration = operation.alternatives[0].duration;
            let machine = &problem.machines[index];
            let setup_start = (ready..500)
                .find(|&setup_start| {
                    let start = setup_start + setup;
                    let end = start + duration;
                    if machine
                        .unavailable
                        .iter()
                        .any(|window| setup_start < window.end && end > window.start)
                    {
                        return false;
                    }
                    for usage in &operation.resources {
                        for time in start..end {
                            let load: u64 = expected
                                .iter()
                                .filter(|entry| entry.start <= time && time < entry.end)
                                .flat_map(|entry| &problem.operations[entry.operation].resources)
                                .filter(|existing| existing.resource == usage.resource)
                                .map(|existing| existing.amount)
                                .sum();
                            if load + usage.amount > problem.resources[usage.resource].capacity {
                                return false;
                            }
                        }
                    }
                    true
                })
                .expect("bounded reference fixture must fit");
            let entry = ScheduledOperation {
                operation: index,
                machine: index,
                setup_start,
                start: setup_start + setup,
                end: setup_start + setup + duration,
            };
            assert_eq!(
                actual.operations[index], entry,
                "seed {seed}, operation {index}"
            );
            expected.push(entry);
        }
        validate_schedule(&problem, &actual).unwrap();
    }
}
