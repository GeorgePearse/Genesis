//! Genesis — a native desktop viewer for evolution runs, built with GPUI.
//!
//! A counterpart to the React web UI in `genesis/webui/frontend`: the same
//! runs, lineage tree, program table, score chart and per-program code, diff
//! and evaluation panels, drawn natively on the GPU.
//!
//! ```text
//! genesis-gpui                         # run databases under ./results (or the repo's results/)
//! genesis-gpui --results DIR           # search another directory
//! genesis-gpui --api http://localhost:8080   # the Postgres-backed genesis_rust_backend
//! ```

mod data;
mod highlight;
mod layout;

use data::{RunData, RunInfo, Source};
use gpui::{
    actions, canvas, div, fill, point, prelude::*, px, rgb, size, uniform_list, App, Application,
    Bounds, ClickEvent, Context, FocusHandle, Hsla, KeyBinding, KeyDownEvent, Menu, MenuItem,
    MouseButton, MouseDownEvent, PathBuilder, Pixels, Point, ScrollStrategy, SharedString, Styled,
    StyledText, Task, TitlebarOptions, UniformListScrollHandle, Window, WindowBounds,
    WindowOptions,
};
use highlight::Line;
use layout::TreeLayout;
use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

actions!(genesis, [Quit, Refresh]);

// ---------------------------------------------------------------- theme ----

fn c(hex: u32) -> Hsla {
    rgb(hex).into()
}
const BG: u32 = 0x14161b;
const PANEL: u32 = 0x1b1e25;
const PANEL_ALT: u32 = 0x21252e;
const BORDER: u32 = 0x2c313c;
const TEXT: u32 = 0xd8dee9;
const MUTED: u32 = 0x8a93a6;
const ACCENT: u32 = 0x6cb6ff;
const GOOD: u32 = 0x57d38c;
const BAD: u32 = 0xf06c75;
const GOLD: u32 = 0xf5c451;
const MONO: &str = "Menlo";

/// Score colour for correct programs: blue (low) to yellow (high).
fn score_color(t: f32) -> Hsla {
    let t = t.clamp(0.0, 1.0);
    gpui::hsla(
        (0.62 - 0.47 * t).rem_euclid(1.0),
        0.75,
        0.45 + 0.15 * t,
        1.0,
    )
}

// ----------------------------------------------------------------- tabs ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum LeftTab {
    Tree,
    Programs,
    Metrics,
    BestPath,
    Islands,
}

impl LeftTab {
    const ALL: [LeftTab; 5] = [
        LeftTab::Tree,
        LeftTab::Programs,
        LeftTab::Metrics,
        LeftTab::BestPath,
        LeftTab::Islands,
    ];
    fn label(self) -> &'static str {
        match self {
            LeftTab::Tree => "Tree",
            LeftTab::Programs => "Programs",
            LeftTab::Metrics => "Metrics",
            LeftTab::BestPath => "Path → Best",
            LeftTab::Islands => "Islands",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RightTab {
    Overview,
    Node,
    Code,
    Diff,
    Evaluation,
}

impl RightTab {
    const ALL: [RightTab; 5] = [
        RightTab::Overview,
        RightTab::Node,
        RightTab::Code,
        RightTab::Diff,
        RightTab::Evaluation,
    ];
    fn label(self) -> &'static str {
        match self {
            RightTab::Overview => "Overview",
            RightTab::Node => "Node",
            RightTab::Code => "Code",
            RightTab::Diff => "Diff",
            RightTab::Evaluation => "Evaluation",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SortKey {
    Generation,
    Score,
    Patch,
    Island,
    Cost,
}

// ---------------------------------------------------------------- state ----

#[derive(Clone)]
enum DiffLine {
    Header(String),
    Same(Line),
    Add(Line),
    Del(Line),
}

struct Genesis {
    source: Source,
    runs: Vec<RunInfo>,
    run: Option<usize>,
    data: Option<Arc<RunData>>,
    tree: Option<Rc<TreeLayout>>,
    selected: Option<usize>,
    left: LeftTab,
    right: RightTab,
    sort: (SortKey, bool),
    order: Vec<usize>,
    code_lines: Rc<Vec<Line>>,
    diff_lines: Rc<Vec<DiffLine>>,
    status: Option<(String, bool)>,
    loading: bool,
    auto_refresh: bool,
    focus: FocusHandle,
    table_scroll: UniformListScrollHandle,
    chart_bounds: Rc<Cell<Option<Bounds<Pixels>>>>,
    _poll: Option<Task<()>>,
    _load: Option<Task<()>>,
}

impl Genesis {
    fn new(source: Source, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        window.focus(&focus);
        let mut this = Genesis {
            source,
            runs: Vec::new(),
            run: None,
            data: None,
            tree: None,
            selected: None,
            left: LeftTab::Tree,
            right: RightTab::Overview,
            sort: (SortKey::Score, true),
            order: Vec::new(),
            code_lines: Rc::new(Vec::new()),
            diff_lines: Rc::new(Vec::new()),
            status: None,
            loading: false,
            auto_refresh: true,
            focus,
            table_scroll: UniformListScrollHandle::new(),
            chart_bounds: Rc::new(Cell::new(None)),
            _poll: None,
            _load: None,
        };
        this.refresh_runs(cx);
        this.start_polling(cx);
        this
    }

    fn start_polling(&mut self, cx: &mut Context<Self>) {
        self._poll = Some(cx.spawn(async move |this, cx| loop {
            cx.background_executor().timer(Duration::from_secs(5)).await;
            let keep_going = this
                .update(cx, |this, cx| {
                    if this.auto_refresh && !this.loading && this.run.is_some() {
                        this.reload(false, cx);
                    }
                })
                .is_ok();
            if !keep_going {
                break;
            }
        }));
    }

    fn refresh_runs(&mut self, cx: &mut Context<Self>) {
        let source = self.source.clone();
        self.loading = true;
        let task = cx
            .background_executor()
            .spawn(async move { data::list_runs(&source) });
        self._load = Some(cx.spawn(async move |this, cx| {
            let result = task.await;
            this.update(cx, |this, cx| {
                this.loading = false;
                match result {
                    Ok(runs) => {
                        let current = this.run.map(|i| this.runs[i].key.clone());
                        this.runs = runs;
                        this.status = if this.runs.is_empty() {
                            Some((
                                format!("No run databases found in {}", this.source.describe()),
                                false,
                            ))
                        } else {
                            None
                        };
                        this.run = current
                            .and_then(|k| this.runs.iter().position(|r| r.key == k))
                            .or(if this.runs.is_empty() { None } else { Some(0) });
                        if this.run.is_some() {
                            this.reload(true, cx);
                        }
                    }
                    Err(e) => this.status = Some((format!("{e:#}"), true)),
                }
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }

    fn select_run(&mut self, ix: usize, cx: &mut Context<Self>) {
        if self.run == Some(ix) {
            return;
        }
        self.run = Some(ix);
        self.data = None;
        self.tree = None;
        self.selected = None;
        self.reload(true, cx);
    }

    /// Load the current run's programs. `fresh` resets the selection to the best program.
    fn reload(&mut self, fresh: bool, cx: &mut Context<Self>) {
        let Some(run) = self.run.and_then(|i| self.runs.get(i)).cloned() else {
            return;
        };
        let source = self.source.clone();
        self.loading = true;
        let task = cx.background_executor().spawn(async move {
            data::load_programs(&source, &run).map(|p| {
                let d = RunData::new(p);
                let t = TreeLayout::new(&d);
                (d, t)
            })
        });
        self._load = Some(cx.spawn(async move |this, cx| {
            let result = task.await;
            this.update(cx, |this, cx| {
                this.loading = false;
                match result {
                    Ok((d, t)) => {
                        let unchanged = this.data.as_ref().is_some_and(|old| {
                            old.programs.len() == d.programs.len() && old.best == d.best
                        });
                        if unchanged && !fresh {
                            return;
                        }
                        let keep = this
                            .selected
                            .and_then(|i| this.data.as_ref().map(|d| d.programs[i].id.clone()));
                        let d = Arc::new(d);
                        this.selected = if fresh {
                            d.best
                                .or(if d.programs.is_empty() { None } else { Some(0) })
                        } else {
                            keep.and_then(|id| d.by_id.get(&id).copied()).or(d.best)
                        };
                        this.data = Some(d);
                        this.tree = Some(Rc::new(t));
                        this.status = None;
                        this.resort();
                        this.update_selection_views();
                    }
                    Err(e) => this.status = Some((format!("{e:#}"), true)),
                }
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }

    fn resort(&mut self) {
        let Some(d) = &self.data else { return };
        let mut order: Vec<usize> = (0..d.programs.len()).collect();
        let (key, desc) = self.sort;
        order.sort_by(|&a, &b| {
            let (pa, pb) = (&d.programs[a], &d.programs[b]);
            let o = match key {
                SortKey::Generation => pa.generation.cmp(&pb.generation),
                SortKey::Score => pa
                    .score
                    .unwrap_or(f64::MIN)
                    .partial_cmp(&pb.score.unwrap_or(f64::MIN))
                    .unwrap_or(std::cmp::Ordering::Equal),
                SortKey::Patch => pa.patch_name.cmp(&pb.patch_name),
                SortKey::Island => pa.island.cmp(&pb.island),
                SortKey::Cost => pa
                    .cost
                    .partial_cmp(&pb.cost)
                    .unwrap_or(std::cmp::Ordering::Equal),
            };
            if desc {
                o.reverse()
            } else {
                o
            }
        });
        self.order = order;
    }

    fn select(&mut self, ix: usize, cx: &mut Context<Self>) {
        self.selected = Some(ix);
        self.update_selection_views();
        if let Some(row) = self.order.iter().position(|&i| i == ix) {
            self.table_scroll
                .scroll_to_item(row, ScrollStrategy::Center);
        }
        cx.notify();
    }

    fn update_selection_views(&mut self) {
        let (Some(d), Some(ix)) = (&self.data, self.selected) else {
            self.code_lines = Rc::new(Vec::new());
            self.diff_lines = Rc::new(Vec::new());
            return;
        };
        let p = &d.programs[ix];
        let new = highlight::highlight(&p.code, &p.language);
        let parent = d.parent_of(ix).map(|i| &d.programs[i]);
        self.diff_lines = Rc::new(build_diff(
            parent.map(|pp| {
                (
                    pp.code.as_str(),
                    highlight::highlight(&pp.code, &pp.language),
                )
            }),
            &p.code,
            &new,
        ));
        self.code_lines = Rc::new(new);
    }

    fn move_selection(&mut self, delta: isize, cx: &mut Context<Self>) {
        if self.order.is_empty() {
            return;
        }
        let row = self
            .selected
            .and_then(|s| self.order.iter().position(|&i| i == s))
            .map(|r| r as isize + delta)
            .unwrap_or(0)
            .clamp(0, self.order.len() as isize - 1) as usize;
        self.select(self.order[row], cx);
    }

    fn on_key(&mut self, ev: &KeyDownEvent, _w: &mut Window, cx: &mut Context<Self>) {
        let ks = &ev.keystroke;
        if ks.modifiers.platform || ks.modifiers.control {
            return;
        }
        match ks.key.as_str() {
            "down" | "j" => self.move_selection(1, cx),
            "up" | "k" => self.move_selection(-1, cx),
            "pagedown" => self.move_selection(20, cx),
            "pageup" => self.move_selection(-20, cx),
            "p" => {
                if let Some(parent) = self
                    .selected
                    .and_then(|s| self.data.as_ref().and_then(|d| d.parent_of(s)))
                {
                    self.select(parent, cx);
                }
            }
            "b" => {
                if let Some(best) = self.data.as_ref().and_then(|d| d.best) {
                    self.select(best, cx);
                }
            }
            "1" | "2" | "3" | "4" | "5" => {
                let i = ks.key.parse::<usize>().unwrap_or(1) - 1;
                self.left = LeftTab::ALL[i];
                cx.notify();
            }
            "c" => {
                self.right = RightTab::Code;
                cx.notify();
            }
            "d" => {
                self.right = RightTab::Diff;
                cx.notify();
            }
            "e" => {
                self.right = RightTab::Evaluation;
                cx.notify();
            }
            "n" => {
                self.right = RightTab::Node;
                cx.notify();
            }
            "o" => {
                self.right = RightTab::Overview;
                cx.notify();
            }
            _ => {}
        }
    }
}

/// A unified diff against the parent. `new_hl` and the parent's highlighted
/// lines supply the syntax colours for each changed or context line.
fn build_diff(parent: Option<(&str, Vec<Line>)>, code: &str, new_hl: &[Line]) -> Vec<DiffLine> {
    let Some((parent, old_hl)) = parent else {
        return vec![DiffLine::Header(
            "No parent program: this is a root of the lineage.".into(),
        )];
    };
    let diff = similar::TextDiff::from_lines(parent, code);
    let mut out = Vec::new();
    for group in diff.grouped_ops(3) {
        let (first, last) = (&group[0], &group[group.len() - 1]);
        out.push(DiffLine::Header(format!(
            "@@ -{},{} +{},{} @@",
            first.old_range().start + 1,
            last.old_range().end - first.old_range().start,
            first.new_range().start + 1,
            last.new_range().end - first.new_range().start,
        )));
        for op in &group {
            for change in diff.iter_changes(op) {
                let line = change
                    .new_index()
                    .and_then(|i| new_hl.get(i))
                    .or_else(|| change.old_index().and_then(|i| old_hl.get(i)))
                    .cloned()
                    .unwrap_or_else(|| {
                        Line::plain(
                            change
                                .value()
                                .trim_end_matches(['\n', '\r'])
                                .replace('\t', "    "),
                        )
                    });
                out.push(match change.tag() {
                    similar::ChangeTag::Equal => DiffLine::Same(line),
                    similar::ChangeTag::Insert => DiffLine::Add(line),
                    similar::ChangeTag::Delete => {
                        // Deleted lines only exist in the parent.
                        let old = change.old_index().and_then(|i| old_hl.get(i)).cloned();
                        DiffLine::Del(old.unwrap_or(line))
                    }
                });
            }
        }
    }
    if out.is_empty() {
        out.push(DiffLine::Header("Identical to its parent.".into()));
    }
    out
}

// ------------------------------------------------------------ rendering ----

fn fmt_score(s: Option<f64>) -> String {
    s.map_or("—".into(), |s| format!("{s:.4}"))
}

fn pill(text: impl Into<SharedString>, color: u32) -> gpui::Div {
    div()
        .px_1p5()
        .rounded_sm()
        .text_xs()
        .text_color(c(color))
        .bg(c(color).opacity(0.14))
        .child(text.into())
}

fn kv(k: &'static str, v: impl Into<SharedString>) -> gpui::Div {
    div()
        .flex()
        .gap_3()
        .py_0p5()
        .child(div().w(px(120.)).flex_none().text_color(c(MUTED)).child(k))
        .child(div().flex_1().child(v.into()))
}

fn section(title: &'static str) -> gpui::Div {
    div()
        .mt_3()
        .mb_1()
        .text_xs()
        .text_color(c(MUTED))
        .child(title.to_uppercase())
}

impl Genesis {
    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let run_title = self
            .run
            .and_then(|i| self.runs.get(i))
            .map(|r| format!("{} / {}", r.task, r.label))
            .unwrap_or_default();
        div()
            .flex()
            .items_center()
            .gap_3()
            .h(px(40.))
            .pl(px(84.)) // clear the traffic lights
            .pr_3()
            .border_b_1()
            .border_color(c(BORDER))
            .bg(c(PANEL))
            .child(
                div()
                    .text_color(c(ACCENT))
                    .font_weight(gpui::FontWeight::BOLD)
                    .child("Genesis"),
            )
            .child(div().text_color(c(MUTED)).text_sm().child(run_title))
            .child(div().flex_1())
            .when(self.loading, |d| {
                d.child(div().text_xs().text_color(c(MUTED)).child("loading…"))
            })
            .child(
                div()
                    .id("auto")
                    .cursor_pointer()
                    .px_2()
                    .py_0p5()
                    .rounded_md()
                    .text_xs()
                    .border_1()
                    .border_color(c(BORDER))
                    .text_color(c(if self.auto_refresh { GOOD } else { MUTED }))
                    .child(if self.auto_refresh {
                        "● live"
                    } else {
                        "○ paused"
                    })
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.auto_refresh = !this.auto_refresh;
                        cx.notify();
                    })),
            )
            .child(
                div()
                    .id("refresh")
                    .cursor_pointer()
                    .px_2()
                    .py_0p5()
                    .rounded_md()
                    .text_xs()
                    .border_1()
                    .border_color(c(BORDER))
                    .hover(|s| s.bg(c(PANEL_ALT)))
                    .child("Refresh  ⌘R")
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.refresh_runs(cx))),
            )
    }

    fn render_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut list = div()
            .id("runs")
            .flex()
            .flex_col()
            .flex_1()
            .overflow_y_scroll()
            .px_2()
            .pb_2();
        let mut last_task: Option<&str> = None;
        for (ix, r) in self.runs.iter().enumerate() {
            if last_task != Some(r.task.as_str()) {
                list = list.child(
                    div()
                        .mt_3()
                        .mb_1()
                        .px_1()
                        .text_xs()
                        .text_color(c(MUTED))
                        .child(r.task.clone()),
                );
                last_task = Some(r.task.as_str());
            }
            let active = self.run == Some(ix);
            list = list.child(
                div()
                    .id(("run", ix))
                    .cursor_pointer()
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .when(active, |d| d.bg(c(ACCENT).opacity(0.18)))
                    .hover(|s| s.bg(c(PANEL_ALT)))
                    .child(
                        div()
                            .text_sm()
                            .text_color(c(if active { TEXT } else { 0xb8c0cf }))
                            .child(r.label.clone()),
                    )
                    .child(div().text_xs().text_color(c(MUTED)).child(r.detail.clone()))
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| this.select_run(ix, cx)),
                    ),
            );
        }
        div()
            .flex()
            .flex_col()
            .w(px(230.))
            .flex_none()
            .h_full()
            .bg(c(PANEL))
            .border_r_1()
            .border_color(c(BORDER))
            .child(
                div()
                    .px_3()
                    .pt_3()
                    .text_xs()
                    .text_color(c(MUTED))
                    .child(format!(
                        "{} · {}",
                        match self.source {
                            Source::Local(_) => "Local",
                            Source::Api(_) => "API",
                        },
                        self.source.describe()
                    )),
            )
            .child(list)
            .child(
                div()
                    .p_3()
                    .border_t_1()
                    .border_color(c(BORDER))
                    .text_xs()
                    .text_color(c(MUTED))
                    .child("↑↓/jk select · p parent · b best")
                    .child("1–5 views · o n c d e panels"),
            )
    }

    fn render_tabs<T: Copy + PartialEq + 'static>(
        &self,
        id: &'static str,
        tabs: &[T],
        current: T,
        label: fn(T) -> &'static str,
        set: fn(&mut Self, T),
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .flex()
            .gap_1()
            .px_2()
            .h(px(34.))
            .items_center()
            .border_b_1()
            .border_color(c(BORDER))
            .children(tabs.iter().enumerate().map(|(i, &t)| {
                let active = t == current;
                div()
                    .id((id, i))
                    .cursor_pointer()
                    .px_2p5()
                    .py_1()
                    .rounded_md()
                    .text_sm()
                    .text_color(c(if active { TEXT } else { MUTED }))
                    .when(active, |d| d.bg(c(PANEL_ALT)))
                    .hover(|s| s.text_color(c(TEXT)))
                    .child(label(t))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        set(this, t);
                        cx.notify();
                    }))
            }))
    }

    fn empty(&self, msg: &str) -> gpui::AnyElement {
        div()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .text_color(c(MUTED))
            .child(msg.to_string())
            .into_any_element()
    }

    // ---- left views ----

    fn render_tree(&self, d: &Arc<RunData>, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(tree) = self.tree.clone() else {
            return self.empty("Laying out…");
        };
        let scores: Vec<f64> = d
            .programs
            .iter()
            .filter(|p| p.correct)
            .filter_map(|p| p.score)
            .collect();
        let (lo, hi) = scores
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), &s| (a.min(s), b.max(s)));
        let span = if hi > lo { hi - lo } else { 1.0 };
        let on_path: std::collections::HashSet<usize> = d.best_path.iter().copied().collect();

        let edges_tree = tree.clone();
        let edges_path = on_path.clone();
        let edges = canvas(
            |_, _, _| {},
            move |bounds, _, window, _| {
                let o = bounds.origin;
                let at = |(x, y): (f32, f32)| point(o.x + px(x), o.y + px(y));
                let mut normal = PathBuilder::stroke(px(1.));
                let mut best = PathBuilder::stroke(px(2.));
                for &(parent, child) in &edges_tree.edges {
                    let from = match parent {
                        Some(p) => edges_tree.pos[p],
                        None => edges_tree.virtual_root.unwrap_or((0., 0.)),
                    };
                    let to = edges_tree.pos[child];
                    let mid = (from.1 + to.1) / 2.0;
                    let on = parent.is_some_and(|p| edges_path.contains(&p))
                        && edges_path.contains(&child);
                    let b = if on { &mut best } else { &mut normal };
                    b.move_to(at(from));
                    b.line_to(at((from.0, mid)));
                    b.line_to(at((to.0, mid)));
                    b.line_to(at(to));
                }
                if let Ok(p) = normal.build() {
                    window.paint_path(p, c(0x3a4150));
                }
                if let Ok(p) = best.build() {
                    window.paint_path(p, c(GOLD).opacity(0.85));
                }
            },
        )
        .absolute()
        .top_0()
        .left_0()
        .size_full();

        let node = 12.0f32;
        let mut content = div()
            .relative()
            .w(px(tree.width.max(200.)))
            .h(px(tree.height.max(200.)))
            .child(edges);
        if let Some((x, y)) = tree.virtual_root {
            content = content.child(
                div()
                    .absolute()
                    .left(px(x - 5.))
                    .top(px(y - 5.))
                    .size(px(10.))
                    .rounded_full()
                    .bg(c(MUTED)),
            );
        }
        for (i, p) in d.programs.iter().enumerate() {
            let (x, y) = tree.pos[i];
            let selected = self.selected == Some(i);
            let is_best = d.best == Some(i);
            let fillc = match (p.correct, p.score) {
                (true, Some(s)) => score_color(((s - lo) / span) as f32),
                (true, None) => c(GOOD),
                (false, _) => c(BAD).opacity(0.55),
            };
            let sz = if selected { node + 6. } else { node };
            content = content.child(
                div()
                    .id(("node", i))
                    .absolute()
                    .left(px(x - sz / 2.))
                    .top(px(y - sz / 2.))
                    .size(px(sz))
                    .rounded_full()
                    .cursor_pointer()
                    .bg(fillc)
                    .when(p.island_copy, |d| d.opacity(0.5))
                    .when(is_best, |d| d.border_2().border_color(c(GOLD)))
                    .when(selected, |d| d.border_2().border_color(c(0xffffff)))
                    .hover(|s| s.border_2().border_color(c(ACCENT)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.select(i, cx))),
            );
        }
        let legend = div()
            .absolute()
            .bottom_2()
            .left_2()
            .flex()
            .gap_3()
            .px_2()
            .py_1()
            .rounded_md()
            .bg(c(PANEL).opacity(0.92))
            .text_xs()
            .text_color(c(MUTED))
            .child(format!("{} programs", d.programs.len()))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(div().size(px(8.)).rounded_full().bg(score_color(0.)))
                    .child("low")
                    .child(div().size(px(8.)).rounded_full().bg(score_color(1.)))
                    .child("high"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(div().size(px(8.)).rounded_full().bg(c(BAD).opacity(0.55)))
                    .child("incorrect"),
            )
            .child(div().text_color(c(GOLD)).child("━ path to best"));
        div()
            .relative()
            .size_full()
            .child(
                div()
                    .id("tree-scroll")
                    .size_full()
                    .overflow_scroll()
                    .child(content),
            )
            .child(legend)
            .into_any_element()
    }

    fn render_table(&self, d: &Arc<RunData>, cx: &mut Context<Self>) -> gpui::AnyElement {
        let header_cell =
            |this: &Self, id: &'static str, label: &'static str, w: f32, key: Option<SortKey>| {
                let arrow = match key {
                    Some(k) if this.sort.0 == k => {
                        if this.sort.1 {
                            " ↓"
                        } else {
                            " ↑"
                        }
                    }
                    _ => "",
                };
                let mut cell = div()
                    .id(id)
                    .w(px(w))
                    .flex_none()
                    .text_xs()
                    .text_color(c(MUTED))
                    .child(format!("{label}{arrow}"));
                if let Some(k) = key {
                    cell = cell
                        .cursor_pointer()
                        .hover(|s| s.text_color(c(TEXT)))
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.sort = if this.sort.0 == k {
                                (k, !this.sort.1)
                            } else {
                                (k, !matches!(k, SortKey::Generation | SortKey::Patch))
                            };
                            this.resort();
                            cx.notify();
                        }));
                }
                cell
            };
        let header = div()
            .flex()
            .px_3()
            .py_1p5()
            .gap_2()
            .border_b_1()
            .border_color(c(BORDER))
            .child(header_cell(
                self,
                "h-gen",
                "Gen",
                44.,
                Some(SortKey::Generation),
            ))
            .child(header_cell(self, "h-id", "ID", 76., None))
            .child(header_cell(
                self,
                "h-patch",
                "Patch",
                170.,
                Some(SortKey::Patch),
            ))
            .child(header_cell(self, "h-type", "Type", 56., None))
            .child(header_cell(
                self,
                "h-score",
                "Score",
                80.,
                Some(SortKey::Score),
            ))
            .child(header_cell(self, "h-ok", "OK", 30., None))
            .child(header_cell(
                self,
                "h-island",
                "Isl",
                34.,
                Some(SortKey::Island),
            ))
            .child(header_cell(
                self,
                "h-cost",
                "Cost",
                70.,
                Some(SortKey::Cost),
            ))
            .child(header_cell(self, "h-model", "Model", 140., None));

        let data = d.clone();
        let order = self.order.clone();
        let selected = self.selected;
        let best = d.best;
        let list = uniform_list(
            "programs",
            order.len(),
            cx.processor(move |_this, range: std::ops::Range<usize>, _w, cx| {
                range
                    .map(|row| {
                        let i = order[row];
                        let p = &data.programs[i];
                        let sel = selected == Some(i);
                        div()
                            .id(("row", i))
                            .flex()
                            .gap_2()
                            .px_3()
                            .h(px(26.))
                            .items_center()
                            .text_sm()
                            .cursor_pointer()
                            .when(row % 2 == 1, |d| d.bg(c(PANEL).opacity(0.5)))
                            .when(sel, |d| d.bg(c(ACCENT).opacity(0.2)))
                            .hover(|s| s.bg(c(PANEL_ALT)))
                            .child(div().w(px(44.)).flex_none().child(p.generation.to_string()))
                            .child(
                                div()
                                    .w(px(76.))
                                    .flex_none()
                                    .font_family(MONO)
                                    .text_xs()
                                    .text_color(c(MUTED))
                                    .child(p.short_id().to_string()),
                            )
                            .child(
                                div()
                                    .w(px(170.))
                                    .flex_none()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_ellipsis()
                                    .child(p.patch_name.clone()),
                            )
                            .child(
                                div()
                                    .w(px(56.))
                                    .flex_none()
                                    .text_color(c(MUTED))
                                    .child(p.patch_type.clone()),
                            )
                            .child(
                                div()
                                    .w(px(80.))
                                    .flex_none()
                                    .font_family(MONO)
                                    .text_color(c(if best == Some(i) { GOLD } else { TEXT }))
                                    .child(fmt_score(p.score)),
                            )
                            .child(
                                div()
                                    .w(px(30.))
                                    .flex_none()
                                    .text_color(c(if p.correct { GOOD } else { BAD }))
                                    .child(if p.correct { "✓" } else { "✗" }),
                            )
                            .child(
                                div()
                                    .w(px(34.))
                                    .flex_none()
                                    .text_color(c(MUTED))
                                    .child(p.island.map_or("—".into(), |i| i.to_string())),
                            )
                            .child(
                                div()
                                    .w(px(70.))
                                    .flex_none()
                                    .font_family(MONO)
                                    .text_xs()
                                    .text_color(c(MUTED))
                                    .child(format!("${:.4}", p.cost)),
                            )
                            .child(
                                div()
                                    .w(px(140.))
                                    .flex_none()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_ellipsis()
                                    .text_color(c(MUTED))
                                    .child(p.model.clone().unwrap_or_else(|| "—".into())),
                            )
                            .on_click(
                                cx.listener(move |this, _: &ClickEvent, _, cx| this.select(i, cx)),
                            )
                    })
                    .collect()
            }),
        )
        .track_scroll(self.table_scroll.clone())
        .flex_1();
        div()
            .flex()
            .flex_col()
            .size_full()
            .child(header)
            .child(list)
            .into_any_element()
    }

    fn render_metrics(&self, d: &Arc<RunData>, cx: &mut Context<Self>) -> gpui::AnyElement {
        let series = d.score_series();
        let pts: Vec<(f64, f64, bool, usize)> = d
            .programs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.score.map(|s| (p.generation as f64, s, p.correct, i)))
            .collect();
        if pts.is_empty() {
            return self.empty("No scored programs yet.");
        }
        let (mut y0, mut y1) = pts
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
        if y1 - y0 < 1e-9 {
            y0 -= 0.5;
            y1 += 0.5;
        }
        let pad = (y1 - y0) * 0.06;
        let (y0, y1) = (y0 - pad, y1 + pad);
        let x1 = (d.max_generation as f64).max(1.0);
        let selected = self.selected;
        let bounds_cell = self.chart_bounds.clone();

        let chart_pts = pts.clone();
        let chart = canvas(
            move |bounds, _, _| bounds_cell.set(Some(bounds)),
            move |b, _, window, _| {
                let map = |x: f64, y: f64| -> Point<Pixels> {
                    point(
                        b.origin.x + b.size.width * (x / x1) as f32,
                        b.origin.y + b.size.height * (1.0 - ((y - y0) / (y1 - y0)) as f32),
                    )
                };
                // grid
                let mut grid = PathBuilder::stroke(px(1.));
                for k in 0..=4 {
                    let y = y0 + (y1 - y0) * k as f64 / 4.0;
                    grid.move_to(map(0.0, y));
                    grid.line_to(map(x1, y));
                }
                if let Ok(p) = grid.build() {
                    window.paint_path(p, c(BORDER));
                }
                for &(x, y, ok, i) in &chart_pts {
                    let p = map(x, y);
                    let r = if selected == Some(i) { 5.0 } else { 2.5 };
                    let col = if selected == Some(i) {
                        c(0xffffff)
                    } else if ok {
                        c(ACCENT).opacity(0.6)
                    } else {
                        c(BAD).opacity(0.5)
                    };
                    window.paint_quad(
                        fill(
                            Bounds::new(
                                point(p.x - px(r), p.y - px(r)),
                                size(px(r * 2.), px(r * 2.)),
                            ),
                            col,
                        )
                        .corner_radii(px(r)),
                    );
                }
                let line = |pick: &dyn Fn(&data::GenScores) -> Option<f64>,
                            step: bool,
                            width: f32|
                 -> Option<gpui::Path<Pixels>> {
                    let mut pb = PathBuilder::stroke(px(width));
                    let mut prev: Option<Point<Pixels>> = None;
                    for s in &series {
                        let Some(v) = pick(s) else { continue };
                        let p = map(s.0 as f64, v);
                        match prev {
                            None => pb.move_to(p),
                            Some(q) => {
                                if step {
                                    pb.line_to(point(p.x, q.y));
                                }
                                pb.line_to(p);
                            }
                        }
                        prev = Some(p);
                    }
                    prev.and_then(|_| pb.build().ok())
                };
                if let Some(p) = line(&|s| s.3, false, 1.5) {
                    window.paint_path(p, c(MUTED));
                }
                if let Some(p) = line(&|s| s.1, true, 2.5) {
                    window.paint_path(p, c(GOLD));
                }
            },
        )
        .size_full();

        let hit_pts = pts.clone();
        let hit_bounds = self.chart_bounds.clone();
        let plot = div()
            .relative()
            .flex_1()
            .ml(px(64.))
            .mr_4()
            .mt_2()
            .child(chart)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                    let Some(b) = hit_bounds.get() else { return };
                    let best = hit_pts
                        .iter()
                        .map(|&(x, y, _, i)| {
                            let px_ = b.origin.x + b.size.width * (x / x1) as f32;
                            let py_ =
                                b.origin.y + b.size.height * (1.0 - ((y - y0) / (y1 - y0)) as f32);
                            let dx: f32 = (px_ - ev.position.x).into();
                            let dy: f32 = (py_ - ev.position.y).into();
                            (dx * dx + dy * dy, i)
                        })
                        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                    if let Some((dist, i)) = best {
                        if dist < 400.0 {
                            this.select(i, cx);
                        }
                    }
                }),
            );

        let y_labels = div()
            .absolute()
            .left_0()
            .top_2()
            .bottom(px(28.))
            .w(px(58.))
            .flex()
            .flex_col()
            .justify_between()
            .items_end()
            .text_xs()
            .font_family(MONO)
            .text_color(c(MUTED))
            .children(
                (0..=4)
                    .rev()
                    .map(|k| format!("{:.3}", y0 + (y1 - y0) * k as f64 / 4.0)),
            );
        let x_labels = div()
            .flex()
            .justify_between()
            .ml(px(64.))
            .mr_4()
            .h(px(22.))
            .items_center()
            .text_xs()
            .text_color(c(MUTED))
            .child("gen 0")
            .child(format!("gen {}", d.max_generation));
        let legend = div()
            .flex()
            .gap_4()
            .px_4()
            .py_2()
            .text_xs()
            .text_color(c(MUTED))
            .child(div().text_color(c(GOLD)).child("━ best correct so far"))
            .child("━ mean per generation")
            .child(div().text_color(c(ACCENT)).child("● correct"))
            .child(div().text_color(c(BAD)).child("● incorrect"))
            .child("click a point to select it");
        let best = d.best.map(|i| &d.programs[i]);
        let stats = div()
            .flex()
            .gap_6()
            .px_4()
            .pt_3()
            .child(stat(
                "Best score",
                fmt_score(best.and_then(|p| p.score)),
                GOLD,
            ))
            .child(stat("Programs", d.programs.len().to_string(), TEXT))
            .child(stat(
                "Correct",
                format!(
                    "{} ({:.0}%)",
                    d.correct,
                    100.0 * d.correct as f64 / d.programs.len().max(1) as f64
                ),
                GOOD,
            ))
            .child(stat("Generations", d.max_generation.to_string(), TEXT))
            .child(stat("Cost", format!("${:.4}", d.total_cost), TEXT));
        div()
            .flex()
            .flex_col()
            .size_full()
            .child(stats)
            .child(
                div()
                    .relative()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .child(plot)
                    .child(x_labels)
                    .child(y_labels),
            )
            .child(legend)
            .into_any_element()
    }

    fn render_best_path(&self, d: &Arc<RunData>, cx: &mut Context<Self>) -> gpui::AnyElement {
        if d.best_path.is_empty() {
            return self.empty("No best program yet.");
        }
        let mut col = div()
            .id("path")
            .flex()
            .flex_col()
            .size_full()
            .overflow_y_scroll()
            .p_3()
            .gap_1();
        let mut prev: Option<f64> = None;
        for (step, &i) in d.best_path.iter().enumerate() {
            let p = &d.programs[i];
            let delta = match (prev, p.score) {
                (Some(a), Some(b)) => Some(b - a),
                _ => None,
            };
            prev = p.score.or(prev);
            let sel = self.selected == Some(i);
            col = col.child(
                div()
                    .id(("step", i))
                    .flex()
                    .items_center()
                    .gap_3()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .cursor_pointer()
                    .border_1()
                    .border_color(c(if sel { ACCENT } else { BORDER }))
                    .bg(c(PANEL))
                    .hover(|s| s.bg(c(PANEL_ALT)))
                    .child(
                        div()
                            .w(px(28.))
                            .text_color(c(MUTED))
                            .child(format!("{}", step + 1)),
                    )
                    .child(
                        div()
                            .w(px(60.))
                            .text_sm()
                            .child(format!("gen {}", p.generation)),
                    )
                    .child(div().flex_1().child(p.patch_name.clone()))
                    .child(pill(p.patch_type.clone(), ACCENT))
                    .child(div().w(px(80.)).font_family(MONO).child(fmt_score(p.score)))
                    .child(
                        div()
                            .w(px(80.))
                            .font_family(MONO)
                            .text_sm()
                            .text_color(c(match delta {
                                Some(x) if x > 0.0 => GOOD,
                                Some(x) if x < 0.0 => BAD,
                                _ => MUTED,
                            }))
                            .child(delta.map_or(String::new(), |x| format!("{x:+.4}"))),
                    )
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.select(i, cx))),
            );
        }
        col.into_any_element()
    }

    fn render_islands(&self, d: &Arc<RunData>) -> gpui::AnyElement {
        let mut by: std::collections::BTreeMap<Option<i64>, (usize, usize, Option<f64>, f64)> =
            Default::default();
        for p in &d.programs {
            let e = by.entry(p.island).or_default();
            e.0 += 1;
            if p.correct {
                e.1 += 1;
                if let Some(s) = p.score {
                    e.2 = Some(e.2.map_or(s, |b: f64| b.max(s)));
                }
            }
            e.3 += p.cost;
        }
        let overall = d.best.and_then(|i| d.programs[i].score);
        div()
            .flex()
            .flex_wrap()
            .gap_3()
            .p_4()
            .children(by.into_iter().map(|(island, (n, ok, best, cost))| {
                let leader = best.is_some() && best == overall;
                div()
                    .w(px(220.))
                    .p_3()
                    .rounded_lg()
                    .bg(c(PANEL))
                    .border_1()
                    .border_color(c(if leader { GOLD } else { BORDER }))
                    .child(
                        div()
                            .text_color(c(if leader { GOLD } else { TEXT }))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .child(island.map_or("No island".into(), |i| format!("Island {i}"))),
                    )
                    .child(kv("Programs", n.to_string()))
                    .child(kv(
                        "Correct",
                        format!("{ok} ({:.0}%)", 100.0 * ok as f64 / n.max(1) as f64),
                    ))
                    .child(kv("Best", fmt_score(best)))
                    .child(kv("Cost", format!("${cost:.4}")))
            }))
            .into_any_element()
    }

    // ---- right panels ----

    fn render_overview(&self, d: &Arc<RunData>, cx: &mut Context<Self>) -> gpui::AnyElement {
        let mut types: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
        let mut models: std::collections::BTreeMap<&str, usize> = Default::default();
        for p in &d.programs {
            let e = types.entry(p.patch_type.as_str()).or_default();
            e.0 += 1;
            e.1 += usize::from(p.correct);
            if let Some(m) = &p.model {
                *models.entry(m.as_str()).or_default() += 1;
            }
        }
        let run = self.run.and_then(|i| self.runs.get(i));
        let best = d.best.map(|i| (i, &d.programs[i]));
        let mut col = div()
            .id("overview")
            .size_full()
            .overflow_y_scroll()
            .p_4()
            .text_sm()
            .child(section("Run"))
            .child(kv("Task", run.map(|r| r.task.clone()).unwrap_or_default()))
            .child(kv("Run", run.map(|r| r.label.clone()).unwrap_or_default()))
            .child(kv("Programs", d.programs.len().to_string()))
            .child(kv("Correct", d.correct.to_string()))
            .child(kv("Generations", d.max_generation.to_string()))
            .child(kv("Total cost", format!("${:.4}", d.total_cost)))
            .child(kv("Lineage roots", d.roots.len().to_string()));
        if let Some((bi, bp)) = best {
            col = col.child(section("Best program")).child(
                div()
                    .id("best-card")
                    .p_3()
                    .rounded_md()
                    .cursor_pointer()
                    .bg(c(PANEL))
                    .border_1()
                    .border_color(c(GOLD).opacity(0.6))
                    .hover(|s| s.bg(c(PANEL_ALT)))
                    .child(kv("Score", fmt_score(bp.score)))
                    .child(kv("Generation", bp.generation.to_string()))
                    .child(kv("Patch", bp.patch_name.clone()))
                    .child(kv("Path length", d.best_path.len().to_string()))
                    .child(kv("ID", bp.id.clone()))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.select(bi, cx))),
            );
        }
        col = col.child(section("Patch types"));
        for (t, (n, ok)) in types {
            col = col.child(kv_owned(
                t.to_string(),
                format!("{n} programs · {ok} correct"),
            ));
        }
        if !models.is_empty() {
            col = col.child(section("Models"));
            for (m, n) in models {
                col = col.child(kv_owned(m.to_string(), format!("{n} proposals")));
            }
        }
        col.into_any_element()
    }

    fn render_node(&self, d: &Arc<RunData>, ix: usize, cx: &mut Context<Self>) -> gpui::AnyElement {
        let p = &d.programs[ix];
        let link = |label: String, target: usize, id: (&'static str, usize)| {
            div()
                .id(id)
                .cursor_pointer()
                .text_color(c(ACCENT))
                .hover(|s| s.underline())
                .child(label)
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.select(target, cx)))
        };
        let mut col = div()
            .id("node-panel")
            .size_full()
            .overflow_y_scroll()
            .p_4()
            .text_sm()
            .child(section("Program"))
            .child(kv("ID", p.id.clone()))
            .child(kv("Generation", p.generation.to_string()))
            .child(kv("Island", p.island.map_or("—".into(), |i| i.to_string())))
            .child(kv("Language", p.language.clone()))
            .child(kv("Lines", p.code.lines().count().to_string()))
            .child(kv(
                "Complexity",
                p.complexity.map_or("—".into(), |x| format!("{x:.2}")),
            ))
            .when(p.island_copy, |d| {
                d.child(kv("Note", "copy of a program seeded onto this island"))
            })
            .child(section("Proposal"))
            .child(kv("Patch", p.patch_name.clone()))
            .child(kv("Type", p.patch_type.clone()))
            .child(kv("Model", p.model.clone().unwrap_or_else(|| "—".into())))
            .child(kv("Cost", format!("${:.6}", p.cost)))
            .when_some(p.patch_description.clone(), |d, s| {
                d.child(
                    div()
                        .mt_2()
                        .p_2()
                        .rounded_md()
                        .bg(c(PANEL))
                        .text_color(c(0xb8c0cf))
                        .child(s),
                )
            })
            .child(section("Lineage"));
        match d.parent_of(ix) {
            Some(pi) => {
                let pp = &d.programs[pi];
                col = col.child(
                    div()
                        .flex()
                        .gap_3()
                        .child(div().w(px(120.)).text_color(c(MUTED)).child("Parent"))
                        .child(link(
                            format!(
                                "{} · gen {} · {}",
                                pp.short_id(),
                                pp.generation,
                                fmt_score(pp.score)
                            ),
                            pi,
                            ("parent", pi),
                        )),
                );
            }
            None => col = col.child(kv("Parent", "— (root)")),
        }
        let kids = &d.children[ix];
        col = col.child(kv("Children", kids.len().to_string()));
        for &k in kids.iter().take(50) {
            let kp = &d.programs[k];
            col = col.child(div().pl(px(132.)).child(link(
                format!(
                    "{} · gen {} · {} {}",
                    kp.short_id(),
                    kp.generation,
                    fmt_score(kp.score),
                    if kp.correct { "✓" } else { "✗" }
                ),
                k,
                ("child", k),
            )));
        }
        let raw = serde_json::to_string_pretty(&p.metadata).unwrap_or_default();
        col = col.child(section("Raw metadata")).child(
            div()
                .p_2()
                .rounded_md()
                .bg(c(PANEL))
                .font_family(MONO)
                .text_xs()
                .text_color(c(0xb8c0cf))
                .children(
                    raw.lines()
                        .map(|l| div().whitespace_nowrap().child(l.to_string())),
                ),
        );
        col.into_any_element()
    }

    fn render_code(&self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let lines = self.code_lines.clone();
        let gutter = lines.len().to_string().len().max(3);
        uniform_list(
            "code",
            lines.len(),
            cx.processor(move |_this, range: std::ops::Range<usize>, _w, _cx| {
                range
                    .map(|i| {
                        let l = &lines[i];
                        let marker = l.text.contains("EVOLVE-BLOCK");
                        div()
                            .flex()
                            .h(px(19.))
                            .items_center()
                            .font_family(MONO)
                            .text_size(px(12.5))
                            .when(marker, |d| d.bg(c(ACCENT).opacity(0.1)))
                            .child(
                                div()
                                    .w(px(gutter as f32 * 8. + 20.))
                                    .flex_none()
                                    .pr_3()
                                    .text_right()
                                    .text_color(c(0x4f5666))
                                    .child(format!("{}", i + 1)),
                            )
                            .child(div().whitespace_nowrap().text_color(c(TEXT)).child(
                                StyledText::new(l.text.clone()).with_highlights(l.spans.clone()),
                            ))
                    })
                    .collect()
            }),
        )
        .size_full()
        .py_2()
        .into_any_element()
    }

    fn render_diff(&self, d: &Arc<RunData>, ix: usize, cx: &mut Context<Self>) -> gpui::AnyElement {
        let lines = self.diff_lines.clone();
        let (adds, dels) = lines.iter().fold((0, 0), |(a, r), l| match l {
            DiffLine::Add(_) => (a + 1, r),
            DiffLine::Del(_) => (a, r + 1),
            _ => (a, r),
        });
        let parent = d
            .parent_of(ix)
            .map(|pi| d.programs[pi].short_id().to_string());
        let list = uniform_list(
            "diff",
            lines.len(),
            cx.processor(move |_this, range: std::ops::Range<usize>, _w, _cx| {
                range
                    .map(|i| {
                        let (sign, line, fg, bg): (&str, Line, u32, Option<u32>) = match &lines[i] {
                            DiffLine::Header(s) => {
                                ("", Line::plain(s.clone()), ACCENT, Some(PANEL_ALT))
                            }
                            DiffLine::Same(l) => (" ", l.clone(), MUTED, None),
                            DiffLine::Add(l) => ("+", l.clone(), GOOD, Some(0x1d3a2a)),
                            DiffLine::Del(l) => ("-", l.clone(), BAD, Some(0x3d2126)),
                        };
                        div()
                            .flex()
                            .h(px(19.))
                            .items_center()
                            .px_2()
                            .font_family(MONO)
                            .text_size(px(12.5))
                            .text_color(c(fg))
                            .when_some(bg, |d, b| d.bg(c(b)))
                            .child(div().w(px(16.)).flex_none().child(sign))
                            .child(
                                div()
                                    .whitespace_nowrap()
                                    .text_color(c(TEXT))
                                    .child(StyledText::new(line.text).with_highlights(line.spans)),
                            )
                    })
                    .collect()
            }),
        )
        .flex_1();
        div()
            .flex()
            .flex_col()
            .size_full()
            .child(
                div()
                    .flex()
                    .gap_3()
                    .px_3()
                    .py_1p5()
                    .text_xs()
                    .text_color(c(MUTED))
                    .border_b_1()
                    .border_color(c(BORDER))
                    .child(format!(
                        "vs parent {}",
                        parent.unwrap_or_else(|| "—".into())
                    ))
                    .child(div().text_color(c(GOOD)).child(format!("+{adds}")))
                    .child(div().text_color(c(BAD)).child(format!("−{dels}"))),
            )
            .child(list)
            .into_any_element()
    }

    fn render_evaluation(&self, d: &Arc<RunData>, ix: usize) -> gpui::AnyElement {
        let p = &d.programs[ix];
        let metrics = |title: &'static str, m: &[(String, String)]| {
            let mut s = div().child(section(title));
            if m.is_empty() {
                s = s.child(div().text_color(c(MUTED)).child("—"));
            }
            for (k, v) in m {
                s = s.child(kv_owned(k.clone(), v.clone()));
            }
            s
        };
        div()
            .id("eval")
            .size_full()
            .overflow_y_scroll()
            .p_4()
            .text_sm()
            .child(
                div()
                    .flex()
                    .gap_6()
                    .child(stat(
                        "Score",
                        fmt_score(p.score),
                        if d.best == Some(ix) { GOLD } else { TEXT },
                    ))
                    .child(stat(
                        "Correct",
                        if p.correct { "yes" } else { "no" }.to_string(),
                        if p.correct { GOOD } else { BAD },
                    )),
            )
            .child(metrics("Public metrics", &p.public_metrics))
            .child(metrics("Private metrics", &p.private_metrics))
            .child(section("Evaluator feedback"))
            .child(
                div()
                    .p_2()
                    .rounded_md()
                    .bg(c(PANEL))
                    .font_family(MONO)
                    .text_xs()
                    .text_color(c(0xb8c0cf))
                    .children(
                        p.text_feedback
                            .as_deref()
                            .unwrap_or("—")
                            .lines()
                            .map(|l| div().child(l.to_string())),
                    ),
            )
            .when_some(p.stderr.clone(), |el, s| {
                el.child(section("stderr")).child(
                    div()
                        .p_2()
                        .rounded_md()
                        .bg(c(0x2a1c20))
                        .font_family(MONO)
                        .text_xs()
                        .text_color(c(BAD))
                        .children(
                            s.lines()
                                .map(|l| div().child(l.to_string()))
                                .collect::<Vec<_>>(),
                        ),
                )
            })
            .into_any_element()
    }

    fn render_summary(&self, d: &Arc<RunData>) -> Option<impl IntoElement> {
        let ix = self.selected?;
        let p = &d.programs[ix];
        Some(
            div()
                .flex()
                .items_center()
                .gap_2()
                .px_3()
                .h(px(40.))
                .border_b_1()
                .border_color(c(BORDER))
                .bg(c(PANEL))
                .child(
                    div()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .text_ellipsis()
                        .child(p.patch_name.clone()),
                )
                .child(pill(format!("gen {}", p.generation), MUTED))
                .child(pill(
                    fmt_score(p.score),
                    if d.best == Some(ix) { GOLD } else { ACCENT },
                ))
                .child(pill(
                    if p.correct {
                        "✓ correct"
                    } else {
                        "✗ incorrect"
                    },
                    if p.correct { GOOD } else { BAD },
                ))
                .when(d.best == Some(ix), |el| el.child(pill("★ best", GOLD))),
        )
    }
}

fn kv_owned(k: String, v: String) -> gpui::Div {
    div()
        .flex()
        .gap_3()
        .py_0p5()
        .child(div().w(px(120.)).flex_none().text_color(c(MUTED)).child(k))
        .child(div().flex_1().font_family(MONO).text_xs().child(v))
}

fn stat(label: &'static str, value: String, color: u32) -> gpui::Div {
    div()
        .flex()
        .flex_col()
        .child(div().text_xs().text_color(c(MUTED)).child(label))
        .child(
            div()
                .text_lg()
                .text_color(c(color))
                .font_family(MONO)
                .child(value),
        )
}

impl Render for Genesis {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let data = self.data.clone();
        let left_content: gpui::AnyElement = match &data {
            None if self.runs.is_empty() && !self.loading => self.empty(
                "No runs yet. Try: genesis evolve examples/circle_packing_rs --config configs/rust/offline_demo.yaml",
            ),
            None => self.empty("Loading…"),
            Some(d) if d.programs.is_empty() => self.empty("This run has no programs yet."),
            Some(d) => match self.left {
                LeftTab::Tree => self.render_tree(d, cx),
                LeftTab::Programs => self.render_table(d, cx),
                LeftTab::Metrics => self.render_metrics(d, cx),
                LeftTab::BestPath => self.render_best_path(d, cx),
                LeftTab::Islands => self.render_islands(d),
            },
        };
        let right_content: gpui::AnyElement = match (&data, self.selected) {
            (Some(d), _) if self.right == RightTab::Overview => self.render_overview(d, cx),
            (Some(d), Some(ix)) => match self.right {
                RightTab::Overview => unreachable!(),
                RightTab::Node => self.render_node(d, ix, cx),
                RightTab::Code => self.render_code(cx),
                RightTab::Diff => self.render_diff(d, ix, cx),
                RightTab::Evaluation => self.render_evaluation(d, ix),
            },
            (Some(_), None) => self.empty("Select a program."),
            (None, _) => self.empty(""),
        };
        let summary = data.as_ref().and_then(|d| self.render_summary(d));

        let status = self.status.clone().map(|(msg, err)| {
            div()
                .px_3()
                .py_1()
                .text_xs()
                .bg(c(if err { 0x3d2126 } else { PANEL_ALT }))
                .text_color(c(if err { BAD } else { MUTED }))
                .child(msg)
        });

        div()
            .key_context("Genesis")
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::on_key))
            .on_action(cx.listener(|this, _: &Refresh, _, cx| this.refresh_runs(cx)))
            .flex()
            .flex_col()
            .size_full()
            .bg(c(BG))
            .text_color(c(TEXT))
            .text_sm()
            .child(self.render_header(cx))
            .children(status)
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .child(self.render_sidebar(cx))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w_0()
                            .child(self.render_tabs(
                                "ltab",
                                &LeftTab::ALL,
                                self.left,
                                LeftTab::label,
                                |s, t| s.left = t,
                                cx,
                            ))
                            .child(div().flex_1().min_h_0().child(left_content)),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .w(px(520.))
                            .flex_none()
                            .border_l_1()
                            .border_color(c(BORDER))
                            .children(summary)
                            .child(self.render_tabs(
                                "rtab",
                                &RightTab::ALL,
                                self.right,
                                RightTab::label,
                                |s, t| s.right = t,
                                cx,
                            ))
                            .child(div().flex_1().min_h_0().child(right_content)),
                    ),
            )
    }
}

// ----------------------------------------------------------------- main ----

fn parse_source() -> Source {
    let mut args = std::env::args().skip(1);
    let mut source = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--api" => source = args.next().map(Source::Api),
            "--results" => source = args.next().map(|p| Source::Local(PathBuf::from(p))),
            "-h" | "--help" => {
                println!("genesis-gpui [--results DIR | --api URL]");
                std::process::exit(0);
            }
            other => eprintln!("ignoring unknown argument {other}"),
        }
    }
    source
        .or_else(|| std::env::var("GENESIS_API_URL").ok().map(Source::Api))
        .or_else(|| {
            std::env::var("GENESIS_RESULTS")
                .ok()
                .map(|p| Source::Local(p.into()))
        })
        .unwrap_or_else(|| {
            let cwd = PathBuf::from("results");
            if cwd.is_dir() {
                return Source::Local(std::fs::canonicalize(&cwd).unwrap_or(cwd));
            }
            // The repository's results/ directory, relative to this crate.
            let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../results");
            Source::Local(std::fs::canonicalize(&repo).unwrap_or(repo))
        })
}

fn main() {
    let source = parse_source();
    Application::new().run(move |cx: &mut App| {
        cx.on_action(|_: &Quit, cx| cx.quit());
        cx.bind_keys([
            KeyBinding::new("cmd-q", Quit, None),
            KeyBinding::new("cmd-r", Refresh, Some("Genesis")),
        ]);
        cx.set_menus(vec![Menu {
            name: "Genesis".into(),
            items: vec![
                MenuItem::action("Refresh", Refresh),
                MenuItem::separator(),
                MenuItem::action("Quit Genesis", Quit),
            ],
        }]);
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(1480.), px(900.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Genesis".into()),
                    appears_transparent: true,
                    traffic_light_position: Some(point(px(12.), px(13.))),
                }),
                window_min_size: Some(size(px(1000.), px(600.))),
                ..Default::default()
            },
            |window, cx| cx.new(|cx| Genesis::new(source, window, cx)),
        )
        .expect("open window");
        cx.activate(true);
    });
}
