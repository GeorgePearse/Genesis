//! Where runs come from, and the program records the views draw.
//!
//! Two sources feed the same model: run databases on disk (`programs.sqlite`
//! from the Rust engine, or a legacy Python `*.db`/`*.sqlite`), and the
//! Postgres-backed HTTP API in `genesis_rust_backend` that the web UI uses.

use anyhow::{bail, Context as _, Result};
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub enum Source {
    /// Search a directory tree for run databases.
    Local(PathBuf),
    /// `genesis_rust_backend`, e.g. `http://localhost:8080`.
    Api(String),
}

impl Source {
    pub fn describe(&self) -> String {
        match self {
            Source::Local(p) => p.display().to_string(),
            Source::Api(u) => u.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RunInfo {
    /// A database path, or the run's UUID for the API.
    pub key: String,
    pub task: String,
    pub label: String,
    pub sort_key: String,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub id: String,
    pub parent_id: Option<String>,
    pub code: String,
    pub language: String,
    pub generation: i64,
    pub score: Option<f64>,
    pub correct: bool,
    pub public_metrics: Vec<(String, String)>,
    pub private_metrics: Vec<(String, String)>,
    pub text_feedback: Option<String>,
    pub patch_name: String,
    pub patch_type: String,
    pub patch_description: Option<String>,
    pub model: Option<String>,
    pub cost: f64,
    pub island: Option<i64>,
    pub complexity: Option<f64>,
    pub island_copy: bool,
    pub stderr: Option<String>,
    pub metadata: Value,
}

impl Program {
    pub fn short_id(&self) -> &str {
        &self.id[..self.id.len().min(8)]
    }
}

pub fn list_runs(source: &Source) -> Result<Vec<RunInfo>> {
    let mut runs = match source {
        Source::Local(root) => list_local(root)?,
        Source::Api(base) => list_api(base)?,
    };
    runs.sort_by(|a, b| b.sort_key.cmp(&a.sort_key));
    Ok(runs)
}

pub fn load_programs(source: &Source, run: &RunInfo) -> Result<Vec<Program>> {
    match source {
        Source::Local(_) => load_local(Path::new(&run.key)),
        Source::Api(base) => load_api(base, &run.key),
    }
}

// ---------------------------------------------------------------- local ----

fn list_local(root: &Path) -> Result<Vec<RunInfo>> {
    if !root.exists() {
        bail!("{} does not exist", root.display());
    }
    let mut runs = Vec::new();
    for entry in walkdir::WalkDir::new(root)
        .max_depth(6)
        .into_iter()
        .filter_map(|e| e.ok())
    {
        let path = entry.path();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !entry.file_type().is_file() || !matches!(ext, "sqlite" | "db") {
            continue;
        }
        let Ok(conn) = open_ro(path) else { continue };
        let count: Result<i64, _> =
            conn.query_row("SELECT COUNT(*) FROM programs", [], |r| r.get(0));
        let Ok(count) = count else { continue };
        let correct: i64 = conn
            .query_row("SELECT COALESCE(SUM(correct), 0) FROM programs", [], |r| {
                r.get(0)
            })
            .unwrap_or(0);

        let rel = path.strip_prefix(root).unwrap_or(path);
        let parts: Vec<String> = rel
            .parent()
            .map(|p| {
                p.components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        let (task, label) = match parts.as_slice() {
            [] => ("(root)".to_string(), file_stem(path)),
            [task] => (task.clone(), file_stem(path)),
            [task, rest @ ..] => (task.clone(), rest.join("/")),
        };
        let modified = std::fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        runs.push(RunInfo {
            key: path.to_string_lossy().into_owned(),
            task,
            label,
            sort_key: format!("{modified:020}"),
            detail: format!("{count} programs · {correct} correct"),
        });
    }
    Ok(runs)
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn open_ro(path: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(std::time::Duration::from_secs(2))?;
    Ok(conn)
}

fn load_local(path: &Path) -> Result<Vec<Program>> {
    let conn = open_ro(path).with_context(|| format!("opening {}", path.display()))?;
    let mut stmt = conn.prepare(
        "SELECT id, parent_id, code, language, generation, timestamp, combined_score, \
         correct, public_metrics, private_metrics, text_feedback, metadata, island_idx, complexity \
         FROM programs ORDER BY generation ASC, timestamp ASC",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, Option<String>>(2)?,
            r.get::<_, Option<String>>(3)?,
            r.get::<_, Option<i64>>(4)?,
            r.get::<_, Option<f64>>(5)?,
            r.get::<_, Option<f64>>(6)?,
            r.get::<_, Option<bool>>(7)?,
            r.get::<_, Option<String>>(8)?,
            r.get::<_, Option<String>>(9)?,
            r.get::<_, Option<String>>(10)?,
            r.get::<_, Option<String>>(11)?,
            r.get::<_, Option<i64>>(12)?,
            r.get::<_, Option<f64>>(13)?,
        ))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (id, parent, code, lang, gen, _ts, score, correct, pubm, privm, fb, meta, island, cx) =
            row?;
        let metadata = parse_json(meta.as_deref());
        let mut p = Program {
            id,
            parent_id: parent.filter(|s| !s.is_empty()),
            code: code.unwrap_or_default(),
            language: lang.unwrap_or_else(|| "text".into()),
            generation: gen.unwrap_or(0),
            score: score.filter(|s| s.is_finite()),
            correct: correct.unwrap_or(false),
            public_metrics: flatten_metrics(&parse_json(pubm.as_deref())),
            private_metrics: flatten_metrics(&parse_json(privm.as_deref())),
            text_feedback: fb.filter(|s| !s.trim().is_empty()),
            island,
            complexity: cx,
            metadata,
            ..Default::default()
        };
        fill_from_metadata(&mut p);
        out.push(p);
    }
    Ok(out)
}

// ------------------------------------------------------------------ api ----

fn get_json(url: &str) -> Result<Value> {
    let resp = ureq::get(url)
        .timeout(std::time::Duration::from_secs(15))
        .call()
        .map_err(|e| match e {
            ureq::Error::Status(503, _) => {
                anyhow::anyhow!("database temporarily unavailable (evolution may be running)")
            }
            other => anyhow::anyhow!("{url}: {other}"),
        })?;
    Ok(resp.into_json()?)
}

fn list_api(base: &str) -> Result<Vec<RunInfo>> {
    let base = base.trim_end_matches('/');
    let data = get_json(&format!("{base}/api/runs"))?;
    let runs = data["runs"].as_array().cloned().unwrap_or_default();
    Ok(runs
        .iter()
        .map(|r| {
            let start = r["start_time"].as_str().unwrap_or("").to_string();
            RunInfo {
                key: r["run_id"].as_str().unwrap_or("").to_string(),
                task: r["task_name"].as_str().unwrap_or("unknown").to_string(),
                label: format!(
                    "{} ({})",
                    start.get(..19).unwrap_or(&start).replace('T', " "),
                    r["status"].as_str().unwrap_or("?")
                ),
                sort_key: start,
                detail: format!(
                    "pop {} · {} generations",
                    r["population_size"], r["total_generations"]
                ),
            }
        })
        .collect())
}

fn load_api(base: &str, run_id: &str) -> Result<Vec<Program>> {
    let base = base.trim_end_matches('/');
    let data = get_json(&format!("{base}/api/runs/{run_id}/individuals"))?;
    let items = data["individuals"].as_array().cloned().unwrap_or_default();
    Ok(items
        .into_iter()
        .map(|r| {
            let mut p = Program {
                id: r["id"].as_str().unwrap_or("").to_string(),
                parent_id: r["parent_id"].as_str().map(str::to_string),
                code: r["code"].as_str().unwrap_or("").to_string(),
                language: r["language"].as_str().unwrap_or("text").to_string(),
                generation: r["generation"].as_i64().unwrap_or(0),
                score: r["combined_score"].as_f64(),
                correct: r["correct"].as_bool().unwrap_or(false),
                public_metrics: flatten_metrics(&r["metrics"]),
                text_feedback: r["text_feedback"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                complexity: r["code_size"].as_f64(),
                metadata: r["metadata"].clone(),
                ..Default::default()
            };
            fill_from_metadata(&mut p);
            p
        })
        .collect())
}

// --------------------------------------------------------------- shared ----

fn parse_json(s: Option<&str>) -> Value {
    s.and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or(Value::Null)
}

fn flatten_metrics(v: &Value) -> Vec<(String, String)> {
    let Value::Object(map) = v else {
        return Vec::new();
    };
    map.iter()
        .map(|(k, v)| {
            let s = match v {
                Value::Number(n) => match n.as_f64() {
                    Some(f) if f.fract() != 0.0 => format!("{f:.6}"),
                    _ => n.to_string(),
                },
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            (k.clone(), s)
        })
        .collect()
}

fn fill_from_metadata(p: &mut Program) {
    let m = &p.metadata;
    let s = |k: &str| m.get(k).and_then(Value::as_str).map(str::to_string);
    let f = |k: &str| m.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    p.patch_name = s("patch_name").unwrap_or_else(|| "unknown".into());
    p.patch_type = s("patch_type").unwrap_or_else(|| "unknown".into());
    p.patch_description = s("patch_description");
    p.model = s("model_name").or_else(|| s("model"));
    p.cost = f("api_costs") + f("api_cost") + f("embed_cost") + f("novelty_cost") + f("meta_cost");
    p.island_copy = m
        .get("_is_island_copy")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    p.stderr = s("stderr_log").filter(|s| !s.trim().is_empty());
}

/// Per generation: (generation, best correct so far, max, mean).
pub type GenScores = (i64, Option<f64>, Option<f64>, Option<f64>);

/// Indexes and derived facts the views share.
pub struct RunData {
    pub programs: Vec<Program>,
    pub by_id: HashMap<String, usize>,
    pub children: Vec<Vec<usize>>,
    pub roots: Vec<usize>,
    pub best: Option<usize>,
    pub best_path: Vec<usize>,
    pub total_cost: f64,
    pub correct: usize,
    pub max_generation: i64,
}

impl RunData {
    pub fn new(programs: Vec<Program>) -> Self {
        let by_id: HashMap<String, usize> = programs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id.clone(), i))
            .collect();
        let mut children = vec![Vec::new(); programs.len()];
        let mut roots = Vec::new();
        for (i, p) in programs.iter().enumerate() {
            match p.parent_id.as_ref().and_then(|pid| by_id.get(pid)) {
                Some(&parent) if parent != i => children[parent].push(i),
                _ => roots.push(i),
            }
        }
        // Best: correct first, then score (the engine's own ordering).
        let best = programs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.score.is_some())
            .max_by(|(_, a), (_, b)| {
                (a.correct, a.score.unwrap_or(f64::MIN))
                    .partial_cmp(&(b.correct, b.score.unwrap_or(f64::MIN)))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i);
        let mut best_path = Vec::new();
        let mut cur = best;
        while let Some(i) = cur {
            if best_path.contains(&i) {
                break;
            }
            best_path.push(i);
            cur = programs[i]
                .parent_id
                .as_ref()
                .and_then(|pid| by_id.get(pid).copied());
        }
        best_path.reverse();
        let total_cost = programs.iter().map(|p| p.cost).sum();
        let correct = programs.iter().filter(|p| p.correct).count();
        let max_generation = programs.iter().map(|p| p.generation).max().unwrap_or(0);
        RunData {
            programs,
            by_id,
            children,
            roots,
            best,
            best_path,
            total_cost,
            correct,
            max_generation,
        }
    }

    pub fn parent_of(&self, i: usize) -> Option<usize> {
        self.programs[i]
            .parent_id
            .as_ref()
            .and_then(|pid| self.by_id.get(pid).copied())
    }

    /// Per generation: (generation, best correct score so far, max, mean).
    pub fn score_series(&self) -> Vec<GenScores> {
        let mut by_gen: std::collections::BTreeMap<i64, Vec<(f64, bool)>> = Default::default();
        for p in &self.programs {
            if let Some(s) = p.score {
                by_gen.entry(p.generation).or_default().push((s, p.correct));
            }
        }
        let mut best_so_far: Option<f64> = None;
        by_gen
            .into_iter()
            .map(|(g, v)| {
                for &(s, c) in &v {
                    if c {
                        best_so_far = Some(best_so_far.map_or(s, |b| b.max(s)));
                    }
                }
                let max = v.iter().map(|x| x.0).fold(f64::MIN, f64::max);
                let mean = v.iter().map(|x| x.0).sum::<f64>() / v.len() as f64;
                (g, best_so_far, Some(max), Some(mean))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prog(id: &str, parent: Option<&str>, score: f64, correct: bool) -> Program {
        Program {
            id: id.into(),
            parent_id: parent.map(Into::into),
            score: Some(score),
            correct,
            ..Default::default()
        }
    }

    #[test]
    fn best_path_prefers_correct_then_score() {
        let data = RunData::new(vec![
            prog("a", None, 1.0, true),
            prog("b", Some("a"), 2.0, true),
            prog("c", Some("b"), 9.0, false),
            prog("d", Some("b"), 3.0, true),
        ]);
        assert_eq!(data.best, Some(3));
        assert_eq!(data.best_path, vec![0, 1, 3]);
        assert_eq!(data.roots, vec![0]);
        assert_eq!(data.children[1], vec![2, 3]);
    }

    #[test]
    fn missing_parent_becomes_root() {
        let data = RunData::new(vec![prog("x", Some("gone"), 1.0, true)]);
        assert_eq!(data.roots, vec![0]);
    }
}
