//! Multilevel `kosmeo` (`detail: "auto"` above `tuning.coarse_target` nodes) and `springs` (from `exact_below` nodes): the
//! graph is coarsened by [`kosmeo_multilevel::cluster::cluster`], the energy engine lays out the coarsest level
//! (`classic`'s forces where it is dense), and `classic`'s forces refine it down level by level
//! ([`kosmeo_multilevel::create_coarse`]).

use kosmeo_core::engine::{Job, LevelRun};
use kosmeo_core::options::Detail;
use kosmeo_core::rng::Rng;
use kosmeo_core::{
    BudgetUse, Dimensions, Engine, Graph, GraphInput, LayoutOptions, LayoutResult, Preset,
    Progress, Result, Step, Switch, WorkBudget,
};
use kosmeo_multilevel::coarsen::Level;

/// The share of a run's progress the energy phase reports at the target size, the rest the force phase's: the energy
/// phase took 0.8 of 0.85 s on Human pathways (2,890 nodes, measured 2026-12-10). A smaller coarse graph gets a share in
/// proportion, so a star folded into its hub doesn't jump to 90 %.
const ENERGY_SHARE: f32 = 0.9;

/// A coarse graph with more edges per node than this has no sparse structure to lay out: random graphs coarsen into
/// nearly complete ones (20 to 25 nodes with 150 to 300 edges), real ones into sparse ones (Human pathways 347 nodes
/// and 366 edges, US counties 300 and 819, commanche 237 and 623; measured 2026-12-10). The energy engine takes seconds
/// on one (polblogs 10 s on 46 nodes and 718 edges) and draws it no better than `classic`'s forces, which take
/// milliseconds (measured 2026-12-20), so they lay it out.
const DENSE_FROM: usize = 3;

/// `springs` coarsens to a third of `tuning.coarse_target`: its moves compare every pair of nodes, so the energy phase
/// grows faster with the coarse graph than `kosmeo`'s does.
const SPRINGS_TARGET_SHARE: u32 = 3;

/// The `cluster_separation` `springs` refines at when it is unset (0). It gives the nodes more even room than `kosmeo`
/// has and still shows a tree's branches; from 0.9 up large trees and grids are `classic`'s round disc again. The
/// crossings are about the same from 0.5 to 0.9 (five graphs of 1,000 to 5,000 nodes, measured 2027-01-02).
const SPRINGS_SEPARATION: f64 = 0.7;

/// In 3D `springs` makes a quarter of its moves on the coarse graph under `budget: "auto"`: on a grid and a tree of about
/// 1,000 nodes the stress is the same within 0.001, in a third of the time (measured 2027-01-02). In 2D the energy
/// engine halves them itself.
const SPRINGS_MOVES_IN_SPACE: u32 = 4;

/// The moves per node the energy phase plans.
fn steps_of(options: &LayoutOptions) -> u32 {
    let shortened = options.preset == Preset::Springs
        && options.dimensions == Dimensions::Three
        && options.budget == WorkBudget::Auto;
    if shortened {
        options.steps_per_node.div_ceil(SPRINGS_MOVES_IN_SPACE)
    } else {
        options.steps_per_node
    }
}

/// The node count the coarsest level is brought under.
fn target_of(options: &LayoutOptions) -> u32 {
    let target = options.tuning.coarse_target;
    let target = if options.preset == Preset::Springs {
        target / SPRINGS_TARGET_SHARE
    } else {
        target
    };
    options.exact_below.min(target).max(1)
}

/// The blend towards logarithmic attraction the forces refine at.
fn separation_of(options: &LayoutOptions) -> f64 {
    if options.preset == Preset::Springs && options.cluster_separation == 0.0 {
        SPRINGS_SEPARATION
    } else {
        options.cluster_separation
    }
}

/// The coarse path for `kosmeo` or `springs` on `input`, with why it is drawn as it is: on a coarse graph by the energy engine
/// ([`crate::COARSE`], [`crate::SPRINGS_COARSE`]) or by `classic`'s forces, where it is dense or stalled above the target, the input itself when
/// it stalls at its first level ([`crate::DENSE_COARSE`], [`crate::SPRINGS_DENSE_COARSE`]).
///
/// # Errors
///
/// As the energy engine and `classic` for these options.
pub(crate) fn create(
    input: &GraphInput,
    options: &LayoutOptions,
) -> Result<(Box<dyn Engine>, &'static str)> {
    let graph = Graph::new(input);
    let target = target_of(options) as usize;
    let mut rng = Rng::new(options.seed);
    let levels =
        kosmeo_multilevel::cluster::cluster(&graph, target, options.tuning.shrink, &mut rng);
    let top = levels.last().map_or(&graph, |level| &level.graph);
    // A graph that won't coarsen at all stays above the target too: the exact energy engine would take minutes on
    // it, and refuse 20,000 nodes
    let forces = top.edge_count() > DENSE_FROM * top.node_count()
        || !kosmeo_multilevel::cluster::small_enough(top, target);
    let reason = match (options.preset == Preset::Springs, forces) {
        (false, false) => crate::COARSE,
        (false, true) => crate::DENSE_COARSE,
        (true, false) => crate::SPRINGS_COARSE,
        (true, true) => crate::SPRINGS_DENSE_COARSE,
    };
    let run = Coarse::new(input, options, &graph, levels, forces)?;
    Ok((Box::new(run), reason))
}

/// The two phases of a coarse run: the energy engine on the coarsest level, then `classic` down to every node.
struct Coarse {
    input: GraphInput,
    /// Coordinates per node: 2, or 3 in space. One type for both, so the WASM module holds one copy of the run.
    axes: usize,
    /// The force phase's options (`classic`, its share of a numeric budget, the coarse path's gravity).
    force_options: LayoutOptions,
    /// The levels, until the force phase takes them.
    levels: Option<Vec<Level>>,
    /// Whether the coarsest level is laid out by `classic`'s forces, as it is dense or stalled.
    forces: bool,
    /// Per input node, its node on the coarsest level.
    up: Vec<u32>,
    /// The coarsest level's run: the energy engine, or `classic`'s forces on a dense coarse graph.
    energy: Box<dyn Engine>,
    force: Option<Box<dyn Engine>>,
    /// During the energy phase: every input node at its coarse node's place.
    frame: Vec<f32>,
    /// The share of progress the energy phase reports.
    share: f32,
    /// A stop's share of the whole run, both phases together.
    stopped: Option<f32>,
}

impl Coarse {
    /// The coarse run on `levels` of `graph`: the coarsest level laid out by the energy engine, or by `classic`'s forces
    /// if `forces`.
    fn new(
        input: &GraphInput,
        options: &LayoutOptions,
        graph: &Graph,
        levels: Vec<Level>,
        forces: bool,
    ) -> Result<Self> {
        let n = graph.node_count();
        let mut up: Vec<u32> = (0..input.node_count).collect();
        for level in &levels {
            for v in &mut up {
                *v = level.parent[*v as usize];
            }
        }
        let top = levels.last().map_or(graph, |level| &level.graph);
        let count = top.node_count();
        let target = target_of(options);
        let coarse = coarse_input(input, top, &up, options.tuning.default_radius);
        // A numeric budget is split by the share of nodes each phase lays out
        let (energy_budget, force_budget) = match options.budget {
            WorkBudget::Units(units) => {
                // In u128: a budget near u64::MAX times the coarse node count overflows u64
                let energy = u64::try_from(u128::from(units) * count as u128 / n as u128)
                    .expect("count <= n keeps the share within units")
                    .max(1);
                (
                    WorkBudget::Units(energy),
                    WorkBudget::Units(units.saturating_sub(energy).max(1)),
                )
            }
            WorkBudget::Auto => (WorkBudget::Auto, WorkBudget::Auto),
        };
        let springs = options.preset == Preset::Springs;
        let mut tuning = options.tuning;
        if springs {
            // Nor from this cap up, which a caller may set below the coarse graph's size
            tuning.exact_cap = kosmeo_energy::NODE_LIMIT;
        }
        let energy_options = LayoutOptions {
            // The coarse graph is below the target: the exact engine, never this path again. `springs` keeps its
            // shortened schedule, which the energy engine gives under `auto`
            detail: if springs { Detail::Auto } else { Detail::Full },
            // The energy engine refuses `springs` from here up, and the coarse graph may have as many nodes as it
            exact_below: if springs {
                u32::MAX
            } else {
                options.exact_below
            },
            tuning,
            steps_per_node: steps_of(options),
            budget: energy_budget,
            main_node: options.main_node.map(|v| up[v as usize]),
            hide: kosmeo_core::Hide::None,
            ..options.clone()
        };
        let energy = if forces {
            let classic = LayoutOptions {
                preset: Preset::Classic,
                cluster_separation: separation_of(options),
                ..energy_options
            };
            kosmeo_multilevel::create(&coarse, &classic)?
        } else {
            kosmeo_energy::create(&coarse, &energy_options)?
        };
        let force_options = LayoutOptions {
            preset: Preset::Classic,
            cluster_separation: separation_of(options),
            budget: force_budget,
            gravity: Some(
                options
                    .gravity
                    .unwrap_or(kosmeo_core::options::coarse_gravity(options.dimensions)),
            ),
            // The weak pull leaves more overlaps than classic's on dense graphs (polblogs 667 against 549), on stars
            // (12,055 against 7,723 at 2,000 leaves) and on grid2000 at seeds 1 to 3 (128 to 134 against none);
            // clearing them moves the crossings by 0.1 % at most, and a layout without overlaps keeps its bytes
            // (measured 2026-12-20)
            clear_overlaps: match options.clear_overlaps {
                Switch::Auto => Switch::On,
                set => set,
            },
            ..options.clone()
        };
        let axes = options.dimensions.count();
        let mut run = Self {
            input: input.clone(),
            axes,
            force_options,
            levels: Some(levels),
            forces,
            up,
            energy,
            force: None,
            frame: vec![0.0; axes * n],
            share: ENERGY_SHARE * (count as f32 / target as f32).min(1.0),
            stopped: None,
        };
        run.draw_coarse();
        Ok(run)
    }

    /// Every input node at its coarse node's place.
    fn draw_coarse(&mut self) {
        let (coarse, d) = (self.energy.positions(), self.axes);
        for (q, &u) in self.frame.chunks_mut(d).zip(&self.up) {
            let at = u as usize * d;
            q.copy_from_slice(&coarse[at..at + d]);
        }
    }

    /// Hands the energy phase's layout to `classic`'s refinement.
    fn start_force(&mut self) {
        let levels = self.levels.take().expect("the force phase starts once");
        let (input, options, p) = (&self.input, &self.force_options, self.energy.positions());
        let force = if self.axes == 2 {
            kosmeo_multilevel::create_coarse::<2>(input, options, levels, points(p), self.forces)
        } else {
            kosmeo_multilevel::create_coarse::<3>(input, options, levels, points(p), self.forces)
        };
        self.force =
            Some(force.expect("classic takes every option the coarse path routes (coarse_fits)"));
    }
}

/// Flat positions as points of `D` coordinates.
fn points<const D: usize>(flat: &[f32]) -> Vec<[f64; D]> {
    flat.as_chunks::<D>()
        .0
        .iter()
        .map(|q| std::array::from_fn(|axis| f64::from(q[axis])))
        .collect()
}

/// The coarsest level as an input: each node as large as its members together (their circles' area), with a
/// caption box of their captions' total area. The largest member's size alone (the plan's first rule) left 26 % more
/// overlaps than `classic` on US counties; a folded hub's large circle is spread out again on the way down
/// (`kosmeo_multilevel`'s sunflower).
fn coarse_input(input: &GraphInput, top: &Graph, up: &[u32], radius: f64) -> GraphInput {
    let count = top.node_count();
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a node radius in drawn units, far inside f32"
    )]
    let radius = radius as f32;
    let mut area = vec![0.0_f32; count];
    for (v, &u) in up.iter().enumerate() {
        let r = input.size.as_ref().map_or(radius, |size| size[v]);
        area[u as usize] += r * r;
    }
    let caption = input.caption.as_ref().map(|captions| {
        let mut boxes = vec![0.0_f32; count];
        for (c, &u) in captions.iter().zip(up) {
            boxes[u as usize] += c[0] * c[1];
        }
        boxes.iter().map(|&a| [a.sqrt(), a.sqrt()]).collect()
    });
    let count = u32::try_from(count).expect("a coarse level has fewer nodes than the input");
    GraphInput {
        size: Some(area.iter().map(|&a| a.sqrt()).collect()),
        caption,
        ..GraphInput::new(count, top.edges())
    }
}

impl Engine for Coarse {
    fn step(&mut self, n: u32) -> Step {
        if let Some(force) = &mut self.force {
            let step = force.step(n);
            return Step {
                fraction: self.share + (1.0 - self.share) * step.fraction,
                ..step
            };
        }
        let step = self.energy.step(n);
        self.draw_coarse();
        if step.done {
            self.start_force();
        }
        Step {
            done: false,
            fraction: self.share * step.fraction,
            ..step
        }
    }

    fn positions(&self) -> &[f32] {
        self.force
            .as_ref()
            .map_or(&self.frame, |force| force.positions())
    }

    fn result(&self) -> LayoutResult {
        let mut result = match &self.force {
            Some(force) => force.result(),
            // Before the force phase: the coarse layout on every node, with the coarse graph's measures
            None => LayoutResult {
                positions: self.frame.clone(),
                ..self.energy.result()
            },
        };
        if self.stopped.is_some() {
            result.chosen.stopped = self.stopped;
        }
        result
    }

    fn progress(&self) -> Progress {
        match &self.force {
            Some(force) => {
                let progress = force.progress();
                Progress {
                    fraction: self.share + (1.0 - self.share) * progress.fraction,
                    ..progress
                }
            }
            None => {
                let progress = self.energy.progress();
                Progress {
                    fraction: self.share * progress.fraction,
                    ..progress
                }
            }
        }
    }

    fn budget(&self) -> Option<BudgetUse> {
        // Both phases' use together once the refinement runs
        let energy = self.energy.budget();
        match (energy, self.force.as_ref().and_then(|force| force.budget())) {
            (Some(energy), Some(force)) => Some(energy.and(force)),
            (energy, force) => energy.or(force),
        }
    }

    // The refinement's levels are `classic`'s
    fn take_level(&mut self, at_least: u32) -> Option<Job> {
        self.force.as_mut()?.take_level(at_least)
    }

    fn level_frame(&mut self, positions: &[i32], costs: &[u64]) {
        if let Some(force) = &mut self.force {
            force.level_frame(positions, costs);
        }
    }

    fn give_level(&mut self, run: &LevelRun) -> bool {
        self.force
            .as_mut()
            .is_some_and(|force| force.give_level(run))
    }

    fn finish(&mut self) {
        // Done only once the force phase is: classic reports 1 then
        let done = self
            .force
            .as_ref()
            .is_some_and(|force| force.progress().fraction >= 1.0);
        if !done && self.stopped.is_none() {
            self.stopped = Some(self.progress().fraction);
        }
        if self.force.is_none() {
            // A stop in the energy phase: its layout carried down in one step, with no refinement
            self.energy.finish();
            self.draw_coarse();
            self.start_force();
        }
        if let Some(force) = &mut self.force {
            force.finish();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        COARSE, DENSE_COARSE, KEPT_CLASSIC, KEPT_EXACT, SPRINGS_COARSE, SPRINGS_DENSE_COARSE,
        create_layout, engine_of, layout,
    };
    use kosmeo_core::options::{COARSE_GRAVITY, COARSE_GRAVITY_3D, Detail, Tuning};
    use kosmeo_core::{
        Dimensions, GraphInput, GravityUse, Hide, LayoutError, LayoutOptions, Preset, Start,
        WorkBudget,
    };
    use kosmeo_test_graphs::gnm;

    fn small_target() -> LayoutOptions {
        LayoutOptions {
            tuning: Tuning {
                coarse_target: 300,
                ..Tuning::DEFAULT
            },
            ..LayoutOptions::preset(Preset::Kosmeo)
        }
    }

    /// A square grid of about `n` nodes: sparse and structured, so it coarsens into a sparse coarse graph.
    fn grid(n: u32) -> GraphInput {
        let side = n.isqrt() + u32::from(n.isqrt() * n.isqrt() < n);
        let mut edges = Vec::new();
        for v in 0..n {
            if (v + 1) % side != 0 && v + 1 < n {
                edges.push([v, v + 1]);
            }
            if v + side < n {
                edges.push([v, v + side]);
            }
        }
        GraphInput::new(n, edges)
    }

    #[test]
    fn a_dense_graph_is_laid_out_by_classic_s_forces() {
        // A random graph coarsens into a nearly complete one: classic's forces lay it out, then refine it
        let result =
            layout(&GraphInput::new(2_000, gnm(2_000, 8_000)), &small_target()).expect("lays out");
        assert_eq!(result.drawn_as, "kosmeo");
        assert_eq!(result.drawn_reason, DENSE_COARSE);
        assert_eq!(result.chosen.engine, "force");
        assert!(result.positions.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn a_dense_graph_s_overlaps_are_cleared_under_auto() {
        let input = GraphInput::new(2_000, gnm(2_000, 8_000));
        let measured = LayoutOptions {
            measures: Some(true),
            ..small_target()
        };
        let auto = layout(&input, &measured).expect("lays out");
        assert_eq!(auto.measures.node_overlaps, 0);
        // A caller's `off` is honoured
        let off = LayoutOptions {
            clear_overlaps: kosmeo_core::Switch::Off,
            ..measured
        };
        let kept = layout(&input, &off)
            .expect("lays out")
            .measures
            .node_overlaps;
        assert!(kept > 0, "{kept} overlaps");
    }

    #[test]
    fn a_sparse_coarse_graph_s_overlaps_are_cleared_under_auto() {
        // A star folds into its hub, a coarse graph of one node; its leaves end on each other, more than under classic
        let star = GraphInput::new(1_001, (1..1_001).map(|v| [0, v]).collect());
        let measured = LayoutOptions {
            measures: Some(true),
            ..small_target()
        };
        let auto = layout(&star, &measured).expect("lays out");
        assert_eq!(auto.drawn_reason, COARSE);
        assert_eq!(auto.measures.node_overlaps, 0);
        let off = LayoutOptions {
            clear_overlaps: kosmeo_core::Switch::Off,
            ..measured
        };
        let kept = layout(&star, &off)
            .expect("lays out")
            .measures
            .node_overlaps;
        assert!(kept > 0, "{kept} overlaps");
    }

    #[test]
    fn a_later_stall_is_laid_out_by_classic_s_forces() {
        // The grid's first level keeps 549 of 2,000 nodes, its second 180 of them: at 0.3 the second stalls, above
        // the target
        let options = LayoutOptions {
            tuning: Tuning {
                shrink: 0.3,
                ..small_target().tuning
            },
            ..small_target()
        };
        let result = layout(&grid(2_000), &options).expect("lays out");
        assert_eq!(result.drawn_reason, DENSE_COARSE);
        assert!(result.positions.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn a_dense_graph_does_not_drag() {
        // As no coarse run does
        let input = GraphInput::new(2_000, gnm(2_000, 8_000));
        let mut run = crate::create_layout(&input, &small_target()).expect("creates");
        assert!(matches!(
            run.drag(0, 10.0, 10.0),
            Err(LayoutError::Unsupported { option: "drag", .. })
        ));
        assert!(!run.result().chosen.drag);
    }

    #[test]
    fn hide_on_a_dense_graph_draws_as_kosmeo() {
        let mut input = GraphInput::new(2_000, gnm(2_000, 8_000));
        input.node_type = Some((0..2_000).map(|v| u32::from(v % 10 == 0)).collect());
        let options = LayoutOptions {
            hide: kosmeo_core::options::Hide::Types {
                node: Some(1),
                edge: None,
            },
            ..small_target()
        };
        let mut run = crate::create_layout(&input, &options).expect("creates");
        while !run.step(1_000).done {}
        let result = run.result();
        assert_eq!(result.drawn_as, "kosmeo");
        assert!(!result.chosen.drag);
        assert!(run.drag(1, 10.0, 10.0).is_err());
    }

    #[test]
    fn a_budget_holds_on_a_dense_graph() {
        let budget = 5_000_000;
        let options = LayoutOptions {
            budget: WorkBudget::Units(budget),
            ..small_target()
        };
        let mut run =
            create_layout(&GraphInput::new(2_000, gnm(2_000, 8_000)), &options).expect("creates");
        let (mut spent, mut largest) = (0, 0);
        while !run.step(0).done {
            let now = run.budget().expect("a budget").units;
            largest = largest.max(now - spent);
            spent = now;
        }
        // Both phases are classic's forces: each may pass its share by the iteration that crossed it
        let used = run.result().chosen.budget.expect("a budget");
        assert!(used.cut && used.units <= budget + 2 * largest, "{used:?}");
    }

    #[test]
    fn the_coarse_path_pulls_weakly() {
        let result = layout(&grid(2_000), &small_target()).expect("lays out");
        assert_eq!(
            result.chosen.gravity,
            Some(GravityUse {
                value: COARSE_GRAVITY,
                auto: true
            })
        );
        let space = LayoutOptions {
            dimensions: Dimensions::Three,
            ..small_target()
        };
        let result = layout(&grid(2_000), &space).expect("lays out");
        assert_eq!(
            result.chosen.gravity,
            Some(GravityUse {
                value: COARSE_GRAVITY_3D,
                auto: true
            })
        );
    }

    #[test]
    fn a_set_gravity_is_the_refinement_s() {
        // A caller's gravity is honoured: the same layout as the auto pull set to that value
        let set = LayoutOptions {
            gravity: Some(0.05),
            ..small_target()
        };
        let result = layout(&grid(2_000), &set).expect("lays out");
        assert_eq!(
            result.chosen.gravity,
            Some(GravityUse {
                value: 0.05,
                auto: false
            })
        );
        assert_ne!(
            result.positions,
            layout(&grid(2_000), &small_target())
                .expect("lays out")
                .positions
        );
    }

    #[test]
    fn auto_takes_the_coarse_path_above_the_target() {
        let input = grid(2_000);
        let options = small_target();
        assert_eq!(engine_of(&options, 2_000), "force");
        let result = layout(&input, &options).expect("lays out");
        assert_eq!(result.drawn_as, "kosmeo");
        assert_eq!(result.drawn_reason, COARSE);
        assert_eq!(result.positions.len(), 2 * 2_000);
        assert!(result.positions.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn the_refinement_hands_out_its_levels() {
        let (input, options) = (grid(2_000), small_target());
        let mut run = create_layout(&input, &options).expect("creates");
        assert!(run.take_level(0).is_none(), "the energy phase stays here");
        let mut taken = 0;
        loop {
            if let Some(kosmeo_core::engine::Job::Level(job)) = run.take_level(0) {
                taken += 1;
                // Shown elsewhere, then given up on: the next step starts the level again here
                run.level_frame(&vec![0; job.start.len()], &[1]);
                assert!(run.positions().iter().all(|x| x.is_finite()));
            }
            if run.step(1).done {
                break;
            }
        }
        assert!(taken > 1, "{taken} levels");
        assert_eq!(run.result(), layout(&input, &options).expect("lays out"));
    }

    #[test]
    fn space_takes_the_coarse_path() {
        let options = LayoutOptions {
            dimensions: Dimensions::Three,
            ..small_target()
        };
        assert_eq!(engine_of(&options, 2_000), "force");
        let result = layout(&grid(2_000), &options).expect("lays out");
        assert_eq!(result.drawn_reason, COARSE);
        assert_eq!(result.positions.len(), 3 * 2_000);
        assert!(result.positions.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn full_keeps_the_exact_engine() {
        let options = LayoutOptions {
            detail: Detail::Full,
            ..small_target()
        };
        assert_eq!(engine_of(&options, 2_000), "energy");
    }

    #[test]
    fn fast_draws_classic_from_the_target() {
        let options = LayoutOptions {
            detail: Detail::Fast,
            ..small_target()
        };
        let result = layout(&grid(600), &options).expect("lays out");
        assert_eq!(result.drawn_as, "classic");
        // Its threshold is the coarse path's size, not exact_below
        assert_eq!(
            result.drawn_reason,
            crate::FAST_COARSE,
            "the reason names the coarse size"
        );
    }

    #[test]
    fn options_without_a_place_keep_exact() {
        let n = 2_000_u32;
        let base = small_target();
        let given = LayoutOptions {
            start: Start::Given(vec![0.0; 2 * n as usize]),
            ..base.clone()
        };
        let restarts = LayoutOptions {
            restarts: 2,
            ..base.clone()
        };
        let framed = LayoutOptions {
            frame: Some([800.0, 600.0]),
            ..base.clone()
        };
        for options in [given, restarts, framed] {
            assert_eq!(engine_of(&options, n), "energy", "{options:?}");
            let mut run = create_layout(&grid(n), &options).expect("creates");
            run.finish();
            assert_eq!(run.result().drawn_reason, KEPT_EXACT, "{options:?}");
        }
    }

    #[test]
    fn a_number_budget_bounds_the_coarse_path_in_3d() {
        let options = LayoutOptions {
            dimensions: Dimensions::Three,
            budget: WorkBudget::Units(10_000),
            ..small_target()
        };
        assert_eq!(engine_of(&options, 2_000), "force");
        let used = layout(&grid(2_000), &options).expect("lays out");
        let used = used.chosen.budget.expect("a budget");
        assert!(used.cut && !used.auto, "{used:?}");
    }

    #[test]
    fn a_first_stall_is_laid_out_by_classic_s_forces() {
        // A first round that keeps more than a tenth of the nodes stalls
        let options = LayoutOptions {
            tuning: Tuning {
                shrink: 0.1,
                ..small_target().tuning
            },
            ..small_target()
        };
        let result = layout(&grid(2_000), &options).expect("lays out");
        assert_eq!(result.drawn_as, "kosmeo");
        assert_eq!(result.drawn_reason, DENSE_COARSE);
        assert_eq!(result.chosen.engine, "force");
        assert_eq!(
            result.chosen.gravity,
            Some(GravityUse {
                value: COARSE_GRAVITY,
                auto: true
            })
        );
        assert!(result.positions.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn finish_in_the_energy_phase_is_clean() {
        let input = grid(2_000);
        let mut run = create_layout(&input, &small_target()).expect("creates");
        run.step(1);
        run.finish();
        assert!(run.step(0).done);
        let result = run.result();
        assert_eq!(result.positions.len(), 2 * 2_000);
        assert!(result.positions.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn a_stop_reports_the_whole_run_s_share() {
        let input = grid(2_000);
        // In the energy phase: the share it reached of the whole run, not of the force phase
        let mut run = create_layout(&input, &small_target()).expect("creates");
        run.step(20);
        let reached = run.progress().fraction;
        assert!(reached > 0.0 && reached < 1.0, "{reached}");
        run.finish();
        assert_eq!(run.result().chosen.stopped, Some(reached));
        // Run to its end: no stop to report
        let mut done = create_layout(&input, &small_target()).expect("creates");
        while !done.step(1_000).done {}
        done.finish();
        assert_eq!(done.result().chosen.stopped, None);
    }

    /// The hub's distance to its leaves' centre, and the farthest leaf's distance to the hub.
    fn hub_spread(p: &[f32], hub: usize, leaves: std::ops::Range<usize>) -> (f32, f32) {
        let count = leaves.len() as f32;
        let (mut cx, mut cy, mut far) = (0.0_f32, 0.0_f32, 0.0_f32);
        for v in leaves {
            cx += p[2 * v] / count;
            cy += p[2 * v + 1] / count;
            far = far.max((p[2 * v] - p[2 * hub]).hypot(p[2 * v + 1] - p[2 * hub + 1]));
        }
        ((cx - p[2 * hub]).hypot(cy - p[2 * hub + 1]), far)
    }

    #[test]
    fn the_largest_budget_splits_without_overflow() {
        let options = LayoutOptions {
            budget: WorkBudget::Units(u64::MAX),
            ..small_target()
        };
        assert!(create_layout(&grid(2_000), &options).is_ok());
    }

    #[test]
    fn budget_use_counts_both_phases() {
        // The units spent never go down, the energy phase's kept when the refinement starts
        let mut run = create_layout(&grid(2_000), &small_target()).expect("creates");
        let mut spent = 0;
        loop {
            let step = run.step(20_000);
            let units = run.budget().expect("a coarse run reports its budget").units;
            assert!(units >= spent, "spent {units} after {spent}");
            spent = units;
            if step.done {
                break;
            }
        }
    }

    #[test]
    fn a_trivial_energy_phase_reports_little_progress() {
        // A star folds into its hub: the energy phase has one node to place, so most of the work is still ahead
        let n = 20_001_u32;
        let star = GraphInput::new(n, (1..n).map(|v| [0, v]).collect());
        let mut run = create_layout(&star, &small_target()).expect("creates");
        let first = run.step(1).fraction;
        assert!(first < 0.5, "progress {first} after the energy phase");
    }

    #[test]
    fn a_star_keeps_its_hub_among_its_leaves() {
        let n = 20_001_u32;
        let star = GraphInput::new(n, (1..n).map(|v| [0, v]).collect());
        // With the overlaps left: clearing them takes the room 20,000 leaves need
        let options = LayoutOptions {
            clear_overlaps: kosmeo_core::Switch::Off,
            ..small_target()
        };
        let coarse = layout(&star, &options).expect("lays out");
        let classic = layout(
            &star,
            &LayoutOptions {
                preset: Preset::Classic,
                ..options
            },
        )
        .expect("lays out");
        let (off, far) = hub_spread(&coarse.positions, 0, 1..n as usize);
        let (_, classic_far) = hub_spread(&classic.positions, 0, 1..n as usize);
        // The hub at its leaves' centre, and the leaves no farther out than classic puts them
        assert!(
            off < 0.1 * far,
            "hub {off} off its leaves' centre, farthest leaf {far}"
        );
        assert!(
            far <= 1.5 * classic_far,
            "farthest leaf {far}, classic's {classic_far}"
        );
    }

    #[test]
    fn a_giant_hub_on_a_body_crosses_no_more_than_classic() {
        // A 2,000-node grid with one node carrying 20,000 leaves
        let mut input = grid(2_000);
        let leaves = 20_000_u32;
        input.edges.extend((0..leaves).map(|v| [1_000, 2_000 + v]));
        let input = GraphInput::new(2_000 + leaves, input.edges);
        let options = LayoutOptions {
            measures: Some(true),
            ..small_target()
        };
        let coarse = layout(&input, &options).expect("lays out");
        let classic = layout(
            &input,
            &LayoutOptions {
                preset: Preset::Classic,
                ..options
            },
        )
        .expect("lays out");
        assert!(
            coarse.measures.crossings <= classic.measures.crossings,
            "{} crossings against classic's {}",
            coarse.measures.crossings,
            classic.measures.crossings
        );
    }

    #[test]
    fn components_end_packed() {
        // A main body (a grid), 300 triangles and 500 isolated nodes
        let main = 2_000_u32;
        let mut edges = grid(main).edges;
        for t in 0..300 {
            let v = main + 3 * t;
            edges.extend([[v, v + 1], [v + 1, v + 2], [v + 2, v]]);
        }
        let n = main + 900 + 500;
        let result = layout(&GraphInput::new(n, edges), &small_target()).expect("lays out");
        assert_eq!(result.drawn_reason, COARSE);
        let p = &result.positions;
        let radius = |range: std::ops::Range<u32>| {
            range
                .map(|v| p[2 * v as usize].hypot(p[2 * v as usize + 1]))
                .fold(0.0_f32, f32::max)
        };
        // Everything packed within a few main-body radii of the centre
        assert!(radius(main..n) <= 4.0 * radius(0..main));
    }

    #[test]
    fn hide_routes_the_visible_part() {
        let n = 2_000_u32;
        let input = GraphInput {
            node_type: Some((0..n).map(|v| u32::from(v % 5 == 0)).collect()),
            ..grid(n)
        };
        let options = LayoutOptions {
            hide: Hide::Types {
                node: Some(1),
                edge: None,
            },
            ..small_target()
        };
        let result = layout(&input, &options).expect("lays out");
        assert_eq!(result.positions.len(), 2 * n as usize);
        assert!(result.positions.iter().all(|x| x.is_finite()));
        // The visible part (1,600 nodes) took the coarse path: the energy engine refined by classic's forces
        assert_eq!(result.drawn_as, "kosmeo");
        assert_eq!(result.chosen.engine, "force");
        assert!(result.chosen.gravity.is_some());
    }

    #[test]
    fn hide_with_nothing_hidden_reports_the_coarse_path() {
        let n = 2_000_u32;
        let input = GraphInput {
            node_type: Some(vec![0; n as usize]),
            ..grid(n)
        };
        let options = LayoutOptions {
            hide: Hide::Types {
                node: Some(1),
                edge: None,
            },
            ..small_target()
        };
        let result = layout(&input, &options).expect("lays out");
        assert_eq!(result.drawn_reason, COARSE);
        assert_eq!(result.chosen.engine, "force");
    }

    #[test]
    fn hide_on_a_dense_graph_reports_the_coarse_path() {
        let n = 3_000_u32;
        let input = GraphInput {
            node_type: Some((0..n).map(|v| u32::from(v % 10 == 0)).collect()),
            ..GraphInput::new(n, gnm(n, 12_000))
        };
        let options = LayoutOptions {
            hide: Hide::Types {
                node: Some(1),
                edge: None,
            },
            ..small_target()
        };
        let result = layout(&input, &options).expect("lays out");
        assert_eq!(result.drawn_as, "kosmeo");
        assert_eq!(result.chosen.engine, "force");
        assert_eq!(
            result.chosen.gravity,
            Some(GravityUse {
                value: COARSE_GRAVITY,
                auto: true
            })
        );
    }

    #[test]
    fn at_or_below_the_target_stays_exact() {
        assert_eq!(engine_of(&small_target(), 300), "energy");
    }

    fn springs(dimensions: Dimensions) -> LayoutOptions {
        LayoutOptions {
            dimensions,
            measures: Some(true),
            ..LayoutOptions::preset(Preset::Springs)
        }
    }

    #[test]
    fn springs_draws_a_large_graph_itself_without_overlaps() {
        let sparse = (grid(2_000), SPRINGS_COARSE);
        let dense = (
            GraphInput::new(2_000, gnm(2_000, 8_000)),
            SPRINGS_DENSE_COARSE,
        );
        for (input, reason) in [sparse, dense] {
            for dimensions in [Dimensions::Two, Dimensions::Three] {
                let result = layout(&input, &springs(dimensions)).expect("lays out");

                assert_eq!(
                    result.drawn_as,
                    Preset::Springs.name_in(dimensions),
                    "{reason}"
                );
                assert_eq!(result.drawn_reason, reason);
                assert_eq!(result.measures.node_overlaps, 0, "{dimensions:?} {reason}");
            }
        }
    }

    #[test]
    fn springs_gives_its_nodes_room_unless_a_separation_is_set() {
        let input = grid(1_200);
        let drawn = |cluster_separation| {
            let options = LayoutOptions {
                cluster_separation,
                ..springs(Dimensions::Two)
            };
            layout(&input, &options).expect("lays out").positions
        };

        let unset = drawn(0.0);

        assert_eq!(unset, drawn(super::SPRINGS_SEPARATION));
        assert_ne!(unset, drawn(0.5));
    }

    #[test]
    fn springs_plans_fewer_moves_in_space_unless_a_budget_is_set() {
        let plane = springs(Dimensions::Two);
        let space = springs(Dimensions::Three);
        let budgeted = LayoutOptions {
            budget: WorkBudget::Units(1_000_000),
            ..space.clone()
        };

        assert_eq!(super::steps_of(&plane), plane.steps_per_node);
        assert_eq!(super::steps_of(&space), space.steps_per_node / 4);
        assert_eq!(super::steps_of(&budgeted), space.steps_per_node);
    }

    #[test]
    fn springs_takes_the_coarse_path_however_low_exact_below_is() {
        // The energy engine refuses `springs` from `exact_below` nodes, and the coarse graph may have as many
        for exact_below in [0, 1, 2, 60] {
            let options = LayoutOptions {
                exact_below,
                ..springs(Dimensions::Two)
            };

            let result = layout(&grid(100), &options).expect("lays out");

            assert_eq!(result.drawn_as, "springs", "exact_below {exact_below}");
        }
    }

    #[test]
    fn springs_takes_the_coarse_path_however_low_exact_cap_is() {
        // The energy engine refuses `springs` from this cap too. A high `coarse_target` meets even the default one
        for (exact_cap, coarse_target) in [(1, 300), (50, 300), (400, 3_000)] {
            let mut options = springs(Dimensions::Two);
            options.tuning.exact_cap = exact_cap;
            options.tuning.coarse_target = coarse_target;

            let result = layout(&grid(1_600), &options).expect("lays out");

            assert_eq!(result.drawn_as, "springs", "exact_cap {exact_cap}");
        }
    }

    #[test]
    fn springs_stays_with_classic_where_the_coarse_path_has_no_place() {
        let input = grid(1_200);
        let weighted = GraphInput {
            edge_weights: Some(vec![2.0; input.edges.len()]),
            ..input.clone()
        };
        let plain = springs(Dimensions::Two);
        let framed = LayoutOptions {
            frame: Some([1_200.0, 800.0]),
            ..plain.clone()
        };
        let warm = LayoutOptions {
            previous: Some((0..2 * input.node_count).map(|v| v as f32).collect()),
            ..plain.clone()
        };
        for (input, options) in [(&weighted, &plain), (&input, &framed), (&input, &warm)] {
            let mut run = create_layout(input, options).expect("creates");

            let result = run.result();

            assert_eq!(result.drawn_as, "classic");
            assert_eq!(result.drawn_reason, KEPT_CLASSIC);
            assert!(result.chosen.drag);
            assert_eq!(run.drag(0, 10.0, 10.0), Ok(()));
        }
    }
}
