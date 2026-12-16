use scheduling_solver::decode::genome_from_schedule;
use scheduling_solver::search::SolveStatus;
use scheduling_solver::*;

fn problem(machines: usize, operations: Vec<Operation>) -> Problem {
    Problem {
        resources: Vec::new(),
        inventories: Vec::new(),
        machines: (0..machines)
            .map(|index| Machine {
                id: format!("m{index}"),
                ..Machine::default()
            })
            .collect(),
        operations,
    }
}

fn operation(index: usize, machine: usize, duration: u64, predecessors: &[usize]) -> Operation {
    Operation {
        resources: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        id: format!("o{index}"),
        alternatives: vec![Alternative { machine, duration }],
        predecessors: predecessors.to_vec(),
        release: 0,
        due: None,
        weight: 1,
        family: None,
    }
}

fn options() -> SolveOptions {
    SolveOptions {
        max_evaluations: 2_000,
        restarts: 4,
        threads: 2,
        ..SolveOptions::default()
    }
}

fn genome(count: usize) -> Genome {
    Genome {
        priorities: (0..count as u64).collect(),
        machine_choices: vec![0; count],
    }
}

#[test]
fn empty_and_single_operation_are_proven_optimal() {
    let result = solve(&Problem::default(), &options()).unwrap();
    assert_eq!(result.status, SolveStatus::Optimal);
    assert_eq!(result.schedule.makespan, 0);
    let mut op = operation(0, 0, 7, &[]);
    op.release = 3;
    let problem = problem(1, vec![op]);
    let result = solve(&problem, &options()).unwrap();
    assert_eq!(result.status, SolveStatus::Optimal);
    assert_eq!(result.schedule.makespan, 10);
    validate_schedule(&problem, &result.schedule).unwrap();
}

#[test]
fn tiny_crossed_job_shop_reaches_known_optimum() {
    let problem = problem(
        2,
        vec![
            operation(0, 0, 3, &[]),
            operation(1, 1, 2, &[0]),
            operation(2, 1, 2, &[]),
            operation(3, 0, 1, &[2]),
        ],
    );
    let result = solve(&problem, &options()).unwrap();
    assert_eq!(result.schedule.makespan, 5);
    assert_eq!(result.status, SolveStatus::Optimal);
    validate_schedule(&problem, &result.schedule).unwrap();
}

#[test]
fn flexible_routing_changes_machine_to_reach_known_optimum() {
    let mut problem = problem(2, vec![operation(0, 0, 5, &[]), operation(1, 0, 5, &[])]);
    for operation in &mut problem.operations {
        operation.alternatives.push(Alternative {
            machine: 1,
            duration: 3,
        });
    }
    let result = solve(&problem, &options()).unwrap();
    assert_eq!(result.schedule.makespan, 5);
    assert_eq!(result.status, SolveStatus::Feasible);
    validate_schedule(&problem, &result.schedule).unwrap();
}

#[test]
fn gap_insertion_uses_idle_time_before_a_released_operation() {
    let mut problem = problem(1, vec![operation(0, 0, 2, &[]), operation(1, 0, 3, &[])]);
    problem.operations[0].release = 10;
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[0].start, 10);
    assert_eq!(schedule.operations[1].start, 0);
    assert_eq!(schedule.makespan, 12);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn calendar_blocks_both_processing_and_setup() {
    let mut problem = problem(1, vec![operation(0, 0, 3, &[])]);
    problem.operations[0].release = 2;
    problem.operations[0].family = Some("a".into());
    problem.machines[0].unavailable = vec![TimeWindow { start: 4, end: 9 }];
    problem.machines[0].setup_times = vec![SetupTime {
        from: None,
        to: "a".into(),
        duration: 2,
    }];
    let schedule = decode(&problem, &genome(1)).unwrap();
    assert_eq!(schedule.operations[0].setup_start, 9);
    assert_eq!(schedule.operations[0].start, 11);
    assert_eq!(schedule.operations[0].end, 14);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn insertion_updates_successor_setup_without_moving_processing() {
    let mut problem = problem(1, vec![operation(0, 0, 1, &[]), operation(1, 0, 3, &[])]);
    problem.operations[0].release = 10;
    problem.operations[0].family = Some("c".into());
    problem.operations[1].family = Some("b".into());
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
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[1].start, 0);
    assert_eq!(schedule.operations[0].setup_start, 13);
    assert_eq!(schedule.operations[0].start, 14);
    assert_eq!(schedule.makespan, 15);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn insertion_rejects_successor_setup_that_crosses_calendar() {
    let mut problem = problem(1, vec![operation(0, 0, 6, &[]), operation(1, 0, 2, &[])]);
    problem.operations[0].family = Some("c".into());
    problem.operations[1].family = Some("b".into());
    problem.machines[0].unavailable = vec![TimeWindow { start: 5, end: 10 }];
    problem.machines[0].setup_times = vec![
        SetupTime {
            from: None,
            to: "c".into(),
            duration: 2,
        },
        SetupTime {
            from: Some("b".into()),
            to: "c".into(),
            duration: 4,
        },
    ];
    let schedule = decode(&problem, &genome(2)).unwrap();
    assert_eq!(schedule.operations[0].setup_start, 10);
    assert_eq!(schedule.operations[1].setup_start, 18);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn dag_join_obeys_all_predecessors_and_release_dates() {
    let mut problem = problem(
        3,
        vec![
            operation(0, 0, 3, &[]),
            operation(1, 1, 7, &[0]),
            operation(2, 2, 2, &[0]),
            operation(3, 0, 4, &[1, 2]),
        ],
    );
    problem.operations[2].release = 12;
    let schedule = decode(&problem, &genome(4)).unwrap();
    assert_eq!(schedule.operations[3].start, 14);
    assert_eq!(schedule.makespan, 18);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn weighted_tardiness_prioritizes_high_weight_due_operation() {
    let mut problem = problem(1, vec![operation(0, 0, 4, &[]), operation(1, 0, 2, &[])]);
    problem.operations[0].due = Some(6);
    problem.operations[1].due = Some(2);
    problem.operations[1].weight = 10;
    let mut options = options();
    options.objective = Objective::WeightedTardiness;
    let result = solve(&problem, &options).unwrap();
    assert_eq!(result.schedule.weighted_tardiness, 0);
    assert_eq!(result.schedule.makespan, 6);
    assert_eq!(result.status, SolveStatus::Optimal);
    validate_schedule(&problem, &result.schedule).unwrap();
}

#[test]
fn validation_rejects_every_constraint_violation() {
    let mut problem = problem(2, vec![operation(0, 0, 3, &[]), operation(1, 0, 2, &[0])]);
    let valid = decode(&problem, &genome(2)).unwrap();
    let mut invalid = valid.clone();
    invalid.operations[1].operation = 0;
    assert!(validate_schedule(&problem, &invalid).is_err());
    invalid = valid.clone();
    invalid.operations.pop();
    assert!(validate_schedule(&problem, &invalid).is_err());
    invalid = valid.clone();
    invalid.operations[0].machine = 1;
    assert!(validate_schedule(&problem, &invalid).is_err());
    invalid = valid.clone();
    invalid.operations[0].end = 4;
    assert!(validate_schedule(&problem, &invalid).is_err());
    invalid = valid.clone();
    invalid.operations[1].start = 1;
    invalid.operations[1].setup_start = 1;
    invalid.operations[1].end = 3;
    assert!(validate_schedule(&problem, &invalid).is_err());
    invalid = valid.clone();
    invalid.makespan += 1;
    assert!(validate_schedule(&problem, &invalid).is_err());
    problem.operations[0].release = 1;
    assert!(validate_schedule(&problem, &valid).is_err());
    problem.operations[0].release = 0;
    problem.machines[0]
        .unavailable
        .push(TimeWindow { start: 1, end: 2 });
    assert!(validate_schedule(&problem, &valid).is_err());
}

#[test]
fn validation_rejects_cycles_duplicates_empty_alternatives_and_invalid_calendars() {
    let mut problem = problem(1, vec![operation(0, 0, 1, &[1]), operation(1, 0, 1, &[0])]);
    assert_eq!(
        validate_problem(&problem).unwrap_err().kind,
        ErrorKind::InvalidProblem
    );
    problem.operations[0].predecessors.clear();
    problem.operations[1].predecessors = vec![0, 0];
    assert!(validate_problem(&problem).is_err());
    problem.operations[1].predecessors.clear();
    problem.operations[1].id = "o0".into();
    assert!(validate_problem(&problem).is_err());
    problem.operations[1].id = "o1".into();
    problem.operations[0].alternatives.clear();
    assert!(validate_problem(&problem).is_err());
    problem.operations[0].alternatives.push(Alternative {
        machine: 0,
        duration: 0,
    });
    assert!(validate_problem(&problem).is_err());
    problem.operations[0].alternatives[0].duration = 1;
    problem.machines[0].unavailable = vec![
        TimeWindow { start: 1, end: 3 },
        TimeWindow { start: 2, end: 4 },
    ];
    assert!(validate_problem(&problem).is_err());
}

#[test]
fn integer_limits_return_errors_without_wraparound() {
    let mut problem = problem(1, vec![operation(0, 0, 2, &[])]);
    problem.operations[0].release = u64::MAX - 1;
    assert_eq!(
        validate_problem(&problem).unwrap_err().kind,
        ErrorKind::Overflow
    );
    problem.operations[0].release = u64::MAX - 2;
    let schedule = decode(&problem, &genome(1)).unwrap();
    assert_eq!(schedule.makespan, u64::MAX);
    validate_schedule(&problem, &schedule).unwrap();
    let mut overflow = schedule.clone();
    overflow.operations[0].start = u64::MAX;
    assert_eq!(
        validate_schedule(&problem, &overflow).unwrap_err().kind,
        ErrorKind::Overflow
    );
    problem.operations[0].due = Some(0);
    problem.operations[0].weight = u64::MAX;
    assert_eq!(
        validate_problem(&problem).unwrap_err().kind,
        ErrorKind::Overflow
    );
    let mut many = crate::problem(
        3,
        (0..3)
            .map(|index| operation(index, index, u64::MAX, &[]))
            .collect(),
    );
    for operation in &mut many.operations {
        operation.due = Some(0);
        operation.weight = u64::MAX;
    }
    assert_eq!(
        validate_problem(&many).unwrap_err().kind,
        ErrorKind::Overflow
    );
}

#[test]
fn solve_preserves_external_incumbent_and_accepts_arbitrary_entry_order() {
    let problem = problem(2, vec![operation(0, 0, 3, &[]), operation(1, 1, 2, &[0])]);
    let mut seed = decode(&problem, &genome(2)).unwrap();
    seed.operations.reverse();
    let mut options = options();
    options.initial_schedule = Some(seed.clone());
    let result = solve(&problem, &options).unwrap();
    assert!(result.schedule.makespan <= seed.makespan);
    validate_schedule(&problem, &result.schedule).unwrap();
    assert!(genome_from_schedule(&problem, &seed).is_ok());
    seed.operations[0].end += 1;
    options.initial_schedule = Some(seed);
    assert!(solve(&problem, &options).is_err());
}

#[test]
fn evaluation_budget_and_determinism_hold_across_thread_counts() {
    let problem = generate(&GenerateOptions {
        jobs: 8,
        machines: 5,
        operations_per_job: 5,
        alternatives_per_operation: 2,
        ..GenerateOptions::default()
    })
    .unwrap();
    let mut options = options();
    options.max_evaluations = 1_003;
    options.threads = 1;
    let first = solve(&problem, &options).unwrap();
    options.threads = 4;
    let second = solve(&problem, &options).unwrap();
    assert_eq!(first.schedule, second.schedule);
    assert_eq!(first.genome, second.genome);
    assert_eq!(first.evaluations, second.evaluations);
    assert!(first.evaluations <= options.max_evaluations);
    assert!(first.deterministic);
    assert!(first.first_feasible_ms <= first.elapsed_ms);
    assert_eq!(
        first.genome_reproduces_schedule,
        decode(&problem, &first.genome).is_ok_and(|schedule| schedule == first.schedule)
    );
    options.time_limit_ms = Some(1);
    let timed = solve(&problem, &options).unwrap();
    assert!(!timed.deterministic);
    validate_schedule(&problem, &timed.schedule).unwrap();
}

#[test]
fn external_incumbent_survives_non_triangular_setup_replay() {
    let mut problem = problem(
        2,
        vec![
            operation(0, 0, 1, &[]),
            operation(1, 0, 1, &[3]),
            operation(2, 0, 1, &[]),
            operation(3, 1, 50, &[]),
            operation(4, 0, 5, &[]),
        ],
    );
    problem.operations[0].family = Some("a".into());
    problem.operations[1].family = Some("a".into());
    problem.operations[2].family = Some("c".into());
    problem.operations[4].family = Some("b".into());
    problem.operations[4].release = 49;
    problem.machines[0].setup_times.push(SetupTime {
        from: Some("a".into()),
        to: "b".into(),
        duration: 100,
    });
    let seed = Schedule {
        operations: vec![
            ScheduledOperation {
                operation: 0,
                machine: 0,
                setup_start: 0,
                start: 0,
                end: 1,
            },
            ScheduledOperation {
                operation: 1,
                machine: 0,
                setup_start: 50,
                start: 50,
                end: 51,
            },
            ScheduledOperation {
                operation: 2,
                machine: 0,
                setup_start: 51,
                start: 51,
                end: 52,
            },
            ScheduledOperation {
                operation: 3,
                machine: 1,
                setup_start: 0,
                start: 0,
                end: 50,
            },
            ScheduledOperation {
                operation: 4,
                machine: 0,
                setup_start: 52,
                start: 52,
                end: 57,
            },
        ],
        makespan: 57,
        weighted_tardiness: 0,
    };
    validate_schedule(&problem, &seed).unwrap();
    let options = SolveOptions {
        max_evaluations: 1,
        restarts: 1,
        threads: 1,
        initial_schedule: Some(seed.clone()),
        ..SolveOptions::default()
    };
    let result = solve(&problem, &options).unwrap();
    assert_eq!(result.schedule, seed);
    assert!(!result.genome_reproduces_schedule);
    assert_eq!(decode(&problem, &result.genome).unwrap().makespan, 156);
    assert!(result.first_feasible_ms <= result.elapsed_ms);
}

#[test]
fn familyless_operation_sets_the_following_setup_origin_to_none() {
    let mut problem = problem(
        1,
        vec![
            operation(0, 0, 1, &[]),
            operation(1, 0, 1, &[]),
            operation(2, 0, 1, &[]),
        ],
    );
    problem.operations[0].family = Some("a".into());
    problem.operations[2].family = Some("b".into());
    problem.machines[0].setup_times = vec![
        SetupTime {
            from: Some("a".into()),
            to: "b".into(),
            duration: 100,
        },
        SetupTime {
            from: None,
            to: "b".into(),
            duration: 2,
        },
    ];
    let schedule = decode(&problem, &genome(3)).unwrap();
    assert_eq!(schedule.operations[2].setup_start, 2);
    assert_eq!(schedule.operations[2].start, 4);
    validate_schedule(&problem, &schedule).unwrap();
}

#[test]
fn invalid_search_options_and_malformed_genomes_are_rejected() {
    let problem = problem(1, vec![operation(0, 0, 1, &[])]);
    assert_eq!(
        decode(&problem, &Genome::default()).unwrap_err().kind,
        ErrorKind::InvalidGenome
    );
    let mut options = options();
    options.max_evaluations = 0;
    assert_eq!(
        solve(&problem, &options).unwrap_err().kind,
        ErrorKind::InvalidOptions
    );
    options.max_evaluations = 1;
    options.threads = 0;
    assert_eq!(
        solve(&problem, &options).unwrap_err().kind,
        ErrorKind::InvalidOptions
    );
    options.threads = 1;
    options.initial_genome = Some(Genome::default());
    assert_eq!(
        solve(&problem, &options).unwrap_err().kind,
        ErrorKind::InvalidGenome
    );
}

#[test]
fn randomized_dag_calendar_setup_decodes_pass_independent_validation() {
    for seed in 0..80 {
        let mut problem = generate(&GenerateOptions {
            jobs: 4,
            machines: 3,
            operations_per_job: 4,
            alternatives_per_operation: 2,
            min_duration: 1,
            max_duration: 9,
            seed,
        })
        .unwrap();
        for (index, operation) in problem.operations.iter_mut().enumerate() {
            operation.release = (index as u64 * 7 + seed) % 13;
            operation.due = Some(20 + index as u64);
            operation.weight = index as u64 % 4;
            operation.family = Some(format!("f{}", index % 3));
            if index > 4 && index % 3 == 0 && !operation.predecessors.contains(&(index - 4)) {
                operation.predecessors.push(index - 4);
            }
        }
        for (machine_index, machine) in problem.machines.iter_mut().enumerate() {
            machine.unavailable = vec![
                TimeWindow { start: 30, end: 35 },
                TimeWindow { start: 7, end: 10 },
            ];
            for from in 0..4 {
                for to in 0..3 {
                    machine.setup_times.push(SetupTime {
                        from: (from < 3).then(|| format!("f{from}")),
                        to: format!("f{to}"),
                        duration: (from + to + machine_index) as u64 % 5,
                    });
                }
            }
        }
        let genes = Genome {
            priorities: (0..problem.operations.len())
                .map(|index| (index as u64 * 1237 + seed * 17) % 97)
                .collect(),
            machine_choices: (0..problem.operations.len())
                .map(|index| (index + seed as usize) % 2)
                .collect(),
        };
        let schedule = decode(&problem, &genes).unwrap();
        validate_schedule(&problem, &schedule).unwrap();
        let bounds = lower_bounds(&problem).unwrap();
        assert!(bounds.makespan <= schedule.makespan);
        assert!(bounds.weighted_tardiness <= schedule.weighted_tardiness);
    }
}

#[test]
fn synthetic_search_does_not_regress_dispatch_baseline() {
    for seed in 1..5 {
        let problem = generate(&GenerateOptions {
            jobs: 8,
            machines: 5,
            operations_per_job: 5,
            alternatives_per_operation: 2,
            seed,
            ..GenerateOptions::default()
        })
        .unwrap();
        let baseline = decode(&problem, &genome(problem.operations.len())).unwrap();
        let mut options = options();
        options.initial_schedule = Some(baseline.clone());
        let result = solve(&problem, &options).unwrap();
        assert!(result.schedule.makespan <= baseline.makespan);
        validate_schedule(&problem, &result.schedule).unwrap();
    }
}
