use scheduling_solver::*;

fn stock(initial: u64, supplies: &[(u64, u64)]) -> Inventory {
    Inventory {
        id: "stock".into(),
        initial,
        supplies: supplies
            .iter()
            .map(|&(at, quantity)| Supply { at, quantity })
            .collect(),
    }
}

fn operation(
    index: usize,
    machine: usize,
    duration: u64,
    inputs: &[(usize, u64)],
    outputs: &[(usize, u64)],
) -> Operation {
    let uses = |values: &[(usize, u64)]| {
        values
            .iter()
            .map(|&(inventory, quantity)| InventoryUse {
                inventory,
                quantity,
            })
            .collect()
    };
    Operation {
        id: format!("o{index}"),
        alternatives: vec![Alternative { machine, duration }],
        predecessors: Vec::new(),
        release: 0,
        due: None,
        weight: 1,
        family: None,
        resources: Vec::new(),
        inputs: uses(inputs),
        outputs: uses(outputs),
    }
}

fn problem(machines: usize, inventories: Vec<Inventory>, operations: Vec<Operation>) -> Problem {
    Problem {
        machines: (0..machines)
            .map(|index| Machine {
                id: format!("m{index}"),
                ..Machine::default()
            })
            .collect(),
        inventories,
        operations,
        resources: Vec::new(),
    }
}

fn genome(count: usize) -> Genome {
    Genome {
        priorities: (0..count as u64).collect(),
        machine_choices: vec![0; count],
    }
}

#[test]
fn fixed_supplies_aggregate_and_setup_does_not_consume_stock() {
    let mut problem = problem(
        2,
        vec![stock(0, &[(10, 1), (5, 2), (5, 3)])],
        vec![
            operation(0, 0, 2, &[(0, 5)], &[]),
            operation(1, 1, 1, &[(0, 1)], &[]),
        ],
    );
    problem.operations[0].family = Some("f".into());
    problem.machines[0].setup_times.push(SetupTime {
        from: None,
        to: "f".into(),
        duration: 3,
    });
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[0].setup_start, 2);
    assert_eq!(schedule.operations[0].start, 5);
    assert_eq!(schedule.operations[1].start, 10);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn blocked_ready_consumer_defers_to_a_producer() {
    let problem = problem(
        2,
        vec![stock(0, &[])],
        vec![
            operation(0, 0, 3, &[(0, 2)], &[]),
            operation(1, 1, 2, &[], &[(0, 2)]),
        ],
    );
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[1].start, 0);
    assert_eq!(schedule.operations[1].end, 2);
    assert_eq!(schedule.operations[0].start, 2);
    assert_eq!(schedule.makespan, 5);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn a_greedy_inventory_dead_end_does_not_make_the_problem_invalid() {
    let mut second = stock(0, &[]);
    second.id = "second".into();
    let mut problem = problem(
        3,
        vec![stock(1, &[]), second],
        vec![
            operation(0, 0, 1, &[(0, 1)], &[]),
            operation(1, 1, 2, &[(0, 1)], &[(0, 2), (1, 1)]),
            operation(2, 2, 1, &[(1, 1)], &[]),
        ],
    );
    problem.operations[2].predecessors = vec![0];
    validate_problem(&problem).unwrap();
    assert_eq!(
        decode(&problem, &genome(3)).unwrap_err().kind,
        ErrorKind::NoSchedule
    );
    let seed = Genome {
        priorities: vec![1, 0, 2],
        machine_choices: vec![0; 3],
    };
    let feasible = decode(&problem, &seed).unwrap();
    assert_eq!(feasible.makespan, 4);
    validate_schedule(&problem, &feasible).unwrap();
    let mut options = SolveOptions {
        max_evaluations: 1,
        restarts: 1,
        threads: 1,
        initial_genome: Some(genome(3)),
        ..SolveOptions::default()
    };
    assert_eq!(
        solve(&problem, &options).unwrap_err().kind,
        ErrorKind::NoSchedule
    );
    options.max_evaluations = 100;
    options.restarts = 4;
    validate_schedule(&problem, &solve(&problem, &options).unwrap().schedule).unwrap();
}

#[test]
fn reusable_stock_is_returned_at_completion() {
    let problem = problem(
        2,
        vec![stock(1, &[])],
        vec![
            operation(0, 0, 3, &[(0, 1)], &[(0, 1)]),
            operation(1, 1, 2, &[(0, 1)], &[(0, 1)]),
        ],
    );
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[0].start, 0);
    assert_eq!(schedule.operations[1].start, 3);
    assert_eq!(schedule.makespan, 5);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn earlier_candidate_cannot_steal_a_future_consumers_stock() {
    let mut problem = problem(
        2,
        vec![stock(1, &[(20, 1)])],
        vec![
            operation(0, 0, 1, &[(0, 1)], &[]),
            operation(1, 1, 2, &[(0, 1)], &[]),
        ],
    );
    problem.operations[0].release = 10;
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[0].start, 10);
    assert_eq!(schedule.operations[1].start, 20);
    validate_schedule(&problem, &schedule).unwrap();
    let mut invalid = schedule;
    invalid.operations[1].setup_start = 0;
    invalid.operations[1].start = 0;
    invalid.operations[1].end = 2;
    invalid.makespan = 11;
    let error = validate_schedule(&problem, &invalid).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidSchedule);
    assert!(error.message.contains("inventory"));
}

#[test]
fn temporary_use_can_finish_before_a_reserved_future_debit() {
    let mut problem = problem(
        2,
        vec![stock(1, &[])],
        vec![
            operation(0, 0, 1, &[(0, 1)], &[]),
            operation(1, 1, 2, &[(0, 1)], &[(0, 1)]),
        ],
    );
    problem.operations[0].release = 10;
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[1].start, 0);
    assert_eq!(schedule.operations[1].end, 2);
    validate_schedule(&problem, &schedule).unwrap();
    problem.operations[1].alternatives[0].duration = 12;
    assert_eq!(
        decode(&problem, &genome(2)).unwrap_err().kind,
        ErrorKind::NoSchedule
    );
    let feasible = decode(
        &problem,
        &Genome {
            priorities: vec![1, 0],
            machine_choices: vec![0, 0],
        },
    )
    .unwrap();
    assert_eq!(feasible.operations[0].start, 12);
    validate_schedule(&problem, &feasible).unwrap();
    let options = SolveOptions {
        max_evaluations: 1,
        restarts: 1,
        threads: 1,
        initial_genome: Some(genome(2)),
        initial_schedule: Some(feasible.clone()),
        ..SolveOptions::default()
    };
    assert_eq!(solve(&problem, &options).unwrap().schedule, feasible);
}

#[test]
fn partial_outputs_preserve_the_remaining_future_balance() {
    let mut problem = problem(
        2,
        vec![stock(5, &[])],
        vec![
            operation(0, 0, 1, &[(0, 3)], &[]),
            operation(1, 1, 2, &[(0, 3)], &[(0, 1)]),
        ],
    );
    problem.operations[0].release = 10;
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[1].start, 0);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn same_timestamp_outputs_and_inputs_are_aggregated() {
    let problem = problem(
        3,
        vec![stock(0, &[])],
        vec![
            operation(0, 0, 2, &[(0, 1)], &[]),
            operation(1, 1, 5, &[], &[(0, 2)]),
            operation(2, 2, 3, &[(0, 1)], &[]),
        ],
    );
    let schedule = decode(&problem, &genome(3)).unwrap();
    assert_eq!(schedule.operations[1].end, 5);
    assert_eq!(schedule.operations[0].start, 5);
    assert_eq!(schedule.operations[2].start, 5);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn inventory_flows_combine_with_resources_calendars_setups_and_precedence() {
    let mut second = stock(0, &[]);
    second.id = "second".into();
    let mut problem = problem(
        3,
        vec![stock(0, &[(3, 2)]), second],
        vec![
            operation(0, 0, 2, &[(0, 2)], &[(1, 1)]),
            operation(1, 1, 3, &[(1, 1)], &[]),
            operation(2, 2, 4, &[], &[]),
        ],
    );
    problem.resources.push(Resource {
        id: "pool".into(),
        capacity: 1,
    });
    problem.operations[0].family = Some("f".into());
    problem.operations[1].family = Some("f".into());
    problem.operations[1].predecessors = vec![0];
    problem.operations[1].resources = vec![ResourceUse {
        resource: 0,
        amount: 1,
    }];
    problem.operations[2].resources = vec![ResourceUse {
        resource: 0,
        amount: 1,
    }];
    problem.operations[2].release = 11;
    for machine in &mut problem.machines[..2] {
        machine.setup_times.push(SetupTime {
            from: None,
            to: "f".into(),
            duration: 2,
        });
    }
    problem.machines[0].unavailable = vec![TimeWindow { start: 4, end: 6 }];
    problem.machines[1].unavailable = vec![TimeWindow { start: 11, end: 13 }];
    let schedule = decode(&problem, &genome(3)).unwrap();
    assert_eq!(schedule.operations[0].setup_start, 6);
    assert_eq!(schedule.operations[0].start, 8);
    assert_eq!(schedule.operations[0].end, 10);
    assert_eq!(schedule.operations[1].setup_start, 13);
    assert_eq!(schedule.operations[1].start, 15);
    assert_eq!(schedule.operations[2].start, 11);
    assert_eq!(schedule.operations[2].end, 15);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn selected_alternative_controls_the_output_credit_time() {
    let mut problem = problem(
        3,
        vec![stock(0, &[])],
        vec![
            operation(0, 0, 8, &[], &[(0, 1)]),
            operation(1, 2, 3, &[(0, 1)], &[]),
        ],
    );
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
    assert_eq!(slow.operations[1].start, 8);
    assert_eq!(fast.operations[1].start, 2);
    validate_schedule(&problem, &fast).unwrap();
}

#[test]
fn inventory_arithmetic_supports_stock_above_u64_and_time_horizon_edges() {
    let problem = problem(
        2,
        vec![stock(u64::MAX, &[(0, u64::MAX)])],
        vec![
            operation(0, 0, 1, &[(0, u64::MAX)], &[(0, u64::MAX)]),
            operation(1, 1, 1, &[(0, u64::MAX)], &[]),
        ],
    );
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[1].start, 0);
    validate_schedule(&problem, &schedule).unwrap();
    let mut edge = crate::problem(
        1,
        vec![stock(0, &[(u64::MAX, 1)])],
        vec![operation(0, 0, 1, &[(0, 1)], &[])],
    );
    assert_eq!(
        decode(&edge, &genome(1)).unwrap_err().kind,
        ErrorKind::NoSchedule
    );
    edge.inventories[0].supplies[0].at = u64::MAX - 1;
    let schedule = decode(&edge, &genome(1)).unwrap();
    assert_eq!(schedule.operations[0].start, u64::MAX - 1);
    assert_eq!(schedule.makespan, u64::MAX);
    validate_schedule(&edge, &schedule).unwrap();
}

#[test]
fn invalid_inventory_ids_uses_and_zero_quantities_are_rejected() {
    let valid = problem(
        1,
        vec![stock(2, &[])],
        vec![operation(0, 0, 1, &[(0, 1)], &[(0, 1)])],
    );
    let mut invalid = valid.clone();
    invalid.inventories.push(invalid.inventories[0].clone());
    assert!(validate_problem(&invalid).is_err());
    invalid = valid.clone();
    invalid.inventories[0].id.clear();
    assert!(validate_problem(&invalid).is_err());
    invalid = valid.clone();
    invalid.inventories[0]
        .supplies
        .push(Supply { at: 0, quantity: 0 });
    assert!(validate_problem(&invalid).is_err());
    for is_input in [true, false] {
        for variant in 0..3 {
            invalid = valid.clone();
            let usages = if is_input {
                &mut invalid.operations[0].inputs
            } else {
                &mut invalid.operations[0].outputs
            };
            match variant {
                0 => usages[0].quantity = 0,
                1 => usages[0].inventory = 1,
                _ => usages.push(usages[0]),
            }
            assert!(validate_problem(&invalid).is_err());
        }
    }
    validate_problem(&valid).unwrap();
}

#[test]
fn randomized_balanced_token_flows_have_feasible_decodes() {
    for seed in 0..100_u64 {
        let mut problem = generate(&GenerateOptions {
            jobs: 5,
            machines: 4,
            operations_per_job: 4,
            alternatives_per_operation: 2,
            min_duration: 1,
            max_duration: 9,
            seed,
        })
        .unwrap();
        let mut second = stock(0, &[]);
        second.id = "second".into();
        problem.inventories = vec![stock(1, &[]), second];
        problem.resources = vec![Resource {
            id: "pool".into(),
            capacity: 2,
        }];
        for (index, operation) in problem.operations.iter_mut().enumerate() {
            operation.inputs = vec![InventoryUse {
                inventory: index % 2,
                quantity: 1,
            }];
            operation.outputs = vec![InventoryUse {
                inventory: 1 - index % 2,
                quantity: 1,
            }];
            operation.release = (index as u64 + seed) % 7;
            operation.family = Some(format!("f{}", index % 2));
            operation.resources = vec![ResourceUse {
                resource: 0,
                amount: 1 + (index as u64 + seed) % 2,
            }];
        }
        for machine in &mut problem.machines {
            machine.unavailable = vec![
                TimeWindow { start: 5, end: 8 },
                TimeWindow { start: 20, end: 24 },
            ];
            machine.setup_times = vec![
                SetupTime {
                    from: Some("f0".into()),
                    to: "f1".into(),
                    duration: 2,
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
        if seed < 4 {
            let result = solve(
                &problem,
                &SolveOptions {
                    seed,
                    threads: 2,
                    restarts: 4,
                    max_evaluations: 100,
                    ..SolveOptions::default()
                },
            )
            .unwrap();
            validate_schedule(&problem, &result.schedule).unwrap();
        }
    }
}

#[test]
fn inventory_insertion_matches_an_independent_discrete_time_check() {
    for seed in 0..80_u64 {
        let mut base = problem(
            4,
            vec![stock(3, &[(5, 2), (10, 3), (20, 1)])],
            vec![
                operation(0, 0, 1, &[(0, 3)], &[]),
                operation(1, 1, 4, &[(0, 2)], &[(0, 1)]),
                operation(2, 2, 3, &[(0, 4)], &[(0, 2)]),
            ],
        );
        base.operations[0].release = 10;
        base.operations[2].release = 15;
        let existing = decode(&base, &genome(3)).unwrap();
        let output = (seed * 5) % 9;
        let outputs = if output == 0 {
            Vec::new()
        } else {
            vec![(0, output)]
        };
        let mut candidate = operation(3, 3, 1 + seed % 6, &[(0, 1 + seed % 10)], &outputs);
        candidate.release = seed % 5;
        candidate.family = Some("f".into());
        let setup = seed % 4;
        let duration = candidate.alternatives[0].duration;
        base.machines[3].setup_times = vec![SetupTime {
            from: None,
            to: "f".into(),
            duration: setup,
        }];
        base.machines[3].unavailable = vec![TimeWindow { start: 7, end: 9 }];
        let release = candidate.release;
        base.operations.push(candidate);
        let expected = (release..100).find_map(|setup_start| {
            let entry = ScheduledOperation {
                operation: 3,
                machine: 3,
                setup_start,
                start: setup_start + setup,
                end: setup_start + setup + duration,
            };
            let mut schedule = existing.clone();
            schedule.operations.push(entry);
            schedule.makespan = schedule.makespan.max(entry.end);
            validate_schedule(&base, &schedule).is_ok().then_some(entry)
        });
        match (decode(&base, &genome(4)), expected) {
            (Ok(actual), Some(expected)) => {
                assert_eq!(actual.operations[3], expected, "seed {seed}");
                validate_schedule(&base, &actual).unwrap();
            }
            (Err(error), None) => assert_eq!(error.kind, ErrorKind::NoSchedule),
            (actual, expected) => panic!("seed {seed}: {actual:?} versus {expected:?}"),
        }
    }
}
