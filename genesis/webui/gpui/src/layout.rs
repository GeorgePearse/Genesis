//! Lineage tree layout: a leaf-ordered tidy tree.
//!
//! Each leaf takes the next column; a parent sits midway between its first and
//! last child. Rows are depth from the root. Several roots (the seed and its
//! island copies, or programs whose parent is missing) hang under one virtual
//! root, as in the web UI.

use crate::data::RunData;

pub const DX: f32 = 26.0;
pub const DY: f32 = 54.0;
pub const PAD: f32 = 28.0;

pub struct TreeLayout {
    /// Position of each program, by program index.
    pub pos: Vec<(f32, f32)>,
    /// (parent, child) pairs; `None` parent is the virtual root.
    pub edges: Vec<(Option<usize>, usize)>,
    pub virtual_root: Option<(f32, f32)>,
    pub width: f32,
    pub height: f32,
}

impl TreeLayout {
    pub fn new(data: &RunData) -> Self {
        let n = data.programs.len();
        let mut pos = vec![(0.0f32, 0.0f32); n];
        let mut placed = vec![false; n];
        let mut next_col = 0usize;
        let mut max_depth = 0usize;
        let multi = data.roots.len() > 1;
        let base_depth = usize::from(multi);

        // Children sorted by generation so the tree reads left to right in time.
        let mut kids = data.children.clone();
        for k in &mut kids {
            k.sort_by_key(|&i| (data.programs[i].generation, i));
        }
        let mut roots = data.roots.clone();
        roots.sort_by_key(|&i| (data.programs[i].generation, i));

        // Iterative post-order so deep chains cannot overflow the stack.
        for &root in &roots {
            let mut stack = vec![(root, base_depth, false)];
            while let Some((node, depth, expanded)) = stack.pop() {
                if placed[node] {
                    continue;
                }
                max_depth = max_depth.max(depth);
                let ch: Vec<usize> = kids[node].iter().copied().filter(|&c| !placed[c]).collect();
                if ch.is_empty() && !expanded {
                    pos[node] = (next_col as f32, depth as f32);
                    next_col += 1;
                    placed[node] = true;
                } else if !expanded {
                    stack.push((node, depth, true));
                    for &c in ch.iter().rev() {
                        stack.push((c, depth + 1, false));
                    }
                } else {
                    let xs: Vec<f32> = kids[node]
                        .iter()
                        .filter(|&&c| placed[c])
                        .map(|&c| pos[c].0)
                        .collect();
                    let x = match (xs.first(), xs.last()) {
                        (Some(a), Some(b)) => (a + b) / 2.0,
                        _ => {
                            next_col += 1;
                            (next_col - 1) as f32
                        }
                    };
                    pos[node] = (x, depth as f32);
                    placed[node] = true;
                }
            }
        }

        let to_px = |(c, d): (f32, f32)| (PAD + c * DX, PAD + d * DY);
        let mut edges = Vec::new();
        for (parent, ch) in kids.iter().enumerate() {
            for &c in ch {
                edges.push((Some(parent), c));
            }
        }
        let virtual_root = if multi {
            let xs: Vec<f32> = roots.iter().map(|&r| pos[r].0).collect();
            let mid = (xs.iter().cloned().fold(f32::MAX, f32::min)
                + xs.iter().cloned().fold(f32::MIN, f32::max))
                / 2.0;
            for &r in &roots {
                edges.push((None, r));
            }
            Some(to_px((mid, 0.0)))
        } else {
            None
        };
        let pos: Vec<(f32, f32)> = pos.into_iter().map(to_px).collect();
        TreeLayout {
            pos,
            edges,
            virtual_root,
            width: PAD * 2.0 + next_col.saturating_sub(1) as f32 * DX,
            height: PAD * 2.0 + max_depth as f32 * DY,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Program, RunData};

    fn prog(id: &str, parent: Option<&str>, generation: i64) -> Program {
        Program {
            id: id.into(),
            parent_id: parent.map(Into::into),
            generation,
            ..Default::default()
        }
    }

    #[test]
    fn parent_centred_over_children() {
        let data = RunData::new(vec![
            prog("r", None, 0),
            prog("a", Some("r"), 1),
            prog("b", Some("r"), 2),
        ]);
        let t = TreeLayout::new(&data);
        assert!(t.virtual_root.is_none());
        assert_eq!(t.pos[1].0, PAD);
        assert_eq!(t.pos[2].0, PAD + DX);
        assert_eq!(t.pos[0].0, PAD + DX / 2.0);
        assert!(t.pos[1].1 > t.pos[0].1);
        assert_eq!(t.edges.len(), 2);
    }

    #[test]
    fn several_roots_share_a_virtual_root() {
        let data = RunData::new(vec![prog("a", None, 0), prog("b", None, 0)]);
        let t = TreeLayout::new(&data);
        assert!(t.virtual_root.is_some());
        assert_eq!(t.edges.iter().filter(|e| e.0.is_none()).count(), 2);
    }

    #[test]
    fn deep_chain_does_not_overflow() {
        let mut v = vec![prog("0", None, 0)];
        for i in 1..20_000 {
            v.push(prog(&i.to_string(), Some(&(i - 1).to_string()), i as i64));
        }
        let t = TreeLayout::new(&RunData::new(v));
        assert_eq!(t.pos.len(), 20_000);
    }
}
