//! Rust kernels for the hot loops of OR Studio solvers.
//!
//! Every kernel releases the GIL while it computes and calls back into Python
//! between chunks of work, so the job engine keeps its live progress and the
//! user can still cancel (a callback raising `Cancelled` aborts the kernel).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const HELD_KARP_MAX_NODES: usize = 20; // 2^19 * 19 states ~ 90 MB

fn square(dist: &[Vec<f64>]) -> PyResult<usize> {
    let n = dist.len();
    if dist.iter().any(|row| row.len() != n) {
        return Err(PyValueError::new_err("distance matrix must be square"));
    }
    Ok(n)
}

fn tour_length(dist: &[Vec<f64>], tour: &[usize]) -> f64 {
    (0..tour.len()).map(|i| dist[tour[i]][tour[(i + 1) % tour.len()]]).sum()
}

fn is_symmetric(dist: &[Vec<f64>]) -> bool {
    (0..dist.len()).all(|i| (0..i).all(|j| dist[i][j] == dist[j][i]))
}

/// Change in tour length when `t[i..=k]` is reversed. On an asymmetric matrix the arcs inside the
/// segment change direction too, so their cost difference is added (O(k - i) instead of O(1)).
fn reversal_delta(d: &[Vec<f64>], t: &[usize], i: usize, k: usize, symmetric: bool) -> f64 {
    let (a, b, c, e) = (t[i - 1], t[i], t[k], t[(k + 1) % t.len()]);
    let mut delta = d[a][c] + d[b][e] - d[a][b] - d[c][e];
    if !symmetric {
        delta += (i..k)
            .map(|j| d[t[j + 1]][t[j]] - d[t[j]][t[j + 1]])
            .sum::<f64>();
    }
    delta
}

/// SplitMix64: small, fast, reproducible PRNG (no external crates needed).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Exact TSP by Held-Karp DP. Node 0 is the start. `progress(pct, states)` is called ~100 times.
#[pyfunction]
#[pyo3(signature = (dist, progress=None))]
fn held_karp<'py>(
    py: Python<'py>,
    dist: Vec<Vec<f64>>,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<(Vec<usize>, f64)> {
    let n = square(&dist)?;
    if !(3..=HELD_KARP_MAX_NODES).contains(&n) {
        return Err(PyValueError::new_err(format!(
            "held_karp supports 3..={HELD_KARP_MAX_NODES} nodes, got {n}"
        )));
    }
    let m = n - 1; // nodes 1..n-1 are encoded as bits 0..m-1
    let full = 1usize << m;
    let mut dp = vec![f64::INFINITY; full * m];
    let mut parent = vec![u8::MAX; full * m];
    for j in 0..m {
        dp[(1 << j) * m + j] = dist[0][j + 1];
    }
    let chunk = (full / 100).max(1);
    let mut start = 1usize;
    while start < full {
        let end = (start + chunk).min(full);
        let (dp_ref, par_ref, d) = (&mut dp, &mut parent, &dist);
        py.allow_threads(move || {
            for mask in start..end {
                for last in 0..m {
                    if (mask >> last) & 1 == 0 {
                        continue;
                    }
                    let cost = dp_ref[mask * m + last];
                    if !cost.is_finite() {
                        continue;
                    }
                    let mut rest = !mask & (full - 1);
                    while rest != 0 {
                        let nxt = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        let idx = (mask | (1 << nxt)) * m + nxt;
                        let c = cost + d[last + 1][nxt + 1];
                        if c < dp_ref[idx] {
                            dp_ref[idx] = c;
                            par_ref[idx] = last as u8;
                        }
                    }
                }
            }
        });
        if let Some(cb) = &progress {
            cb.call1((100.0 * end as f64 / full as f64, end * m))?;
        }
        start = end;
    }
    let all = full - 1;
    let (mut best, mut last) = (f64::INFINITY, 0usize);
    for j in 0..m {
        let c = dp[all * m + j] + dist[j + 1][0];
        if c < best {
            best = c;
            last = j;
        }
    }
    if !best.is_finite() {
        return Err(PyValueError::new_err("no finite tour exists"));
    }
    let (mut mask, mut cur, mut tour) = (all, last, Vec::with_capacity(n));
    loop {
        tour.push(cur + 1);
        let p = parent[mask * m + cur];
        mask ^= 1 << cur;
        if p == u8::MAX {
            break;
        }
        cur = p as usize;
    }
    tour.push(0);
    tour.reverse();
    Ok((tour, best))
}

/// Nearest neighbour -> 2-opt -> simulated annealing.
/// `check()` is called between 2-opt passes; `report(it, best, current, temperature)` every 200 SA moves.
/// Returns (best tour, its length, nearest-neighbour length, length after 2-opt).
#[pyfunction]
#[pyo3(signature = (dist, iterations, seed, check=None, report=None))]
fn tsp_heuristic<'py>(
    py: Python<'py>,
    dist: Vec<Vec<f64>>,
    iterations: usize,
    seed: u64,
    check: Option<Bound<'py, PyAny>>,
    report: Option<Bound<'py, PyAny>>,
) -> PyResult<(Vec<usize>, f64, f64, f64)> {
    let n = square(&dist)?;
    if n < 3 {
        return Err(PyValueError::new_err("tsp_heuristic needs at least 3 nodes"));
    }
    // nearest neighbour
    let mut tour = vec![0usize];
    let mut seen = vec![false; n];
    seen[0] = true;
    while tour.len() < n {
        let last = *tour.last().unwrap();
        let nxt = (0..n)
            .filter(|&j| !seen[j])
            .min_by(|&a, &b| dist[last][a].total_cmp(&dist[last][b]))
            .unwrap();
        seen[nxt] = true;
        tour.push(nxt);
    }
    let nn_len = tour_length(&dist, &tour);
    let symmetric = is_symmetric(&dist);
    let mut cur = nn_len;
    // 2-opt, one pass per GIL release
    loop {
        if let Some(cb) = &check {
            cb.call0()?;
        }
        let (t, d) = (&mut tour, &dist);
        let (improved, gain) = py.allow_threads(move || {
            let (mut improved, mut gain) = (false, 0.0);
            for i in 1..n - 1 {
                for k in i + 1..n {
                    let delta = reversal_delta(d, t, i, k, symmetric);
                    if delta < -1e-10 {
                        t[i..=k].reverse();
                        gain += delta;
                        improved = true;
                    }
                }
            }
            (improved, gain)
        });
        cur += gain;
        if !improved {
            break;
        }
    }
    let two_opt_len = cur;
    // simulated annealing, 200 moves per GIL release
    let mut rng = Rng(seed);
    let mut temp = (cur / n as f64 * 0.5).max(1e-9);
    let (mut best, mut best_t) = (cur, tour.clone());
    let mut it = 0usize;
    while it < iterations {
        if let Some(cb) = &report {
            cb.call1((it, best, cur, temp))?;
        }
        let end = (it + 200).min(iterations);
        let (t, d, r) = (&mut tour, &dist, &mut rng);
        let (c2, b2, bt2, temp2) = py.allow_threads(move || {
            let (mut cur, mut best, mut best_t, mut temp) = (cur, best, None::<Vec<usize>>, temp);
            for _ in it..end {
                let i = 1 + r.below(n - 1);
                let mut k = 1 + r.below(n - 1);
                while k == i {
                    k = 1 + r.below(n - 1);
                }
                let (i, k) = if i < k { (i, k) } else { (k, i) };
                let delta = reversal_delta(d, t, i, k, symmetric);
                if delta < 0.0 || r.unit() < (-delta / temp).exp() {
                    t[i..=k].reverse();
                    cur += delta;
                    if cur < best - 1e-10 {
                        best = cur;
                        best_t = Some(t.clone());
                    }
                }
                temp *= 0.9995;
            }
            (cur, best, best_t, temp)
        });
        cur = c2;
        best = b2;
        temp = temp2;
        if let Some(t) = bt2 {
            best_t = t;
        }
        it = end;
    }
    let len = tour_length(&dist, &best_t);
    Ok((best_t, len, nn_len, two_opt_len))
}

#[derive(PartialEq)]
struct State(f64, usize);
impl Eq for State {}
impl Ord for State {
    fn cmp(&self, other: &Self) -> Ordering {
        // min-heap on distance, then node index (deterministic tie-break)
        other.0.total_cmp(&self.0).then_with(|| other.1.cmp(&self.1))
    }
}
impl PartialOrd for State {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Single-source shortest paths over arcs (u, v, w) on nodes 0..n-1.
/// Dijkstra when all weights are >= 0, else Bellman-Ford (`check()` between passes).
/// Returns (dist, prev (-1 = none), algorithm, negative_cycle).
#[pyfunction]
#[pyo3(signature = (n, arcs, source, check=None))]
fn shortest_path<'py>(
    py: Python<'py>,
    n: usize,
    arcs: Vec<(usize, usize, f64)>,
    source: usize,
    check: Option<Bound<'py, PyAny>>,
) -> PyResult<(Vec<f64>, Vec<i64>, String, bool)> {
    if source >= n || arcs.iter().any(|&(u, v, _)| u >= n || v >= n) {
        return Err(PyValueError::new_err("node index out of range"));
    }
    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![-1i64; n];
    dist[source] = 0.0;
    if arcs.iter().all(|&(_, _, w)| w >= 0.0) {
        let (dr, pr, a) = (&mut dist, &mut prev, &arcs);
        py.allow_threads(move || {
            let mut adj = vec![Vec::new(); n];
            for &(u, v, w) in a {
                adj[u].push((v, w));
            }
            let mut done = vec![false; n];
            let mut heap = BinaryHeap::from([State(0.0, source)]);
            while let Some(State(d, u)) = heap.pop() {
                if done[u] {
                    continue;
                }
                done[u] = true;
                for &(v, w) in &adj[u] {
                    if d + w < dr[v] {
                        dr[v] = d + w;
                        pr[v] = u as i64;
                        heap.push(State(dr[v], v));
                    }
                }
            }
        });
        return Ok((dist, prev, "dijkstra".into(), false));
    }
    for _ in 0..n.saturating_sub(1) {
        if let Some(cb) = &check {
            cb.call0()?;
        }
        let (dr, pr, a) = (&mut dist, &mut prev, &arcs);
        let changed = py.allow_threads(move || {
            let mut changed = false;
            for &(u, v, w) in a {
                if dr[u] + w < dr[v] {
                    dr[v] = dr[u] + w;
                    pr[v] = u as i64;
                    changed = true;
                }
            }
            changed
        });
        if !changed {
            break;
        }
    }
    let negative = arcs.iter().any(|&(u, v, w)| dist[u] + w < dist[v] - 1e-12);
    Ok((dist, prev, "bellman_ford".into(), negative))
}

#[pymodule]
fn ors_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(held_karp, m)?)?;
    m.add_function(wrap_pyfunction!(tsp_heuristic, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_path, m)?)?;
    Ok(())
}
