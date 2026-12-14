//! HNSW over int8 vectors, plus exact int8 and binary scans, all permission-aware.
use crate::acl::{Acl, Groups};
use parking_lot::Mutex;
use ragcore::simd::{binarize, dot_i8, hamming, quantize_i8};
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::{
    cell::RefCell,
    cmp::Reverse,
    collections::BinaryHeap,
    sync::atomic::{AtomicU32, Ordering::Relaxed},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum Plan {
    /// Search everything, drop forbidden results afterwards
    PostFilter,
    /// Walk the whole graph, keep only readable documents
    InFilter,
    /// Walk only readable documents, jumping over forbidden neighbours
    TwoHop,
    /// Score every readable document exactly
    Scan,
    /// Shortlist readable documents by 1-bit codes, then rescore with int8
    BinaryScan,
    /// Pick by how much the user can read
    Auto,
}

pub struct Index {
    pub n: usize,
    dim: usize,
    v: Vec<i8>,
    b: Vec<u64>,
    bw: usize,
    m: usize,
    l0: Vec<AtomicU32>,
    up: Vec<Vec<(u32, Vec<u32>)>>,
    lvl: Vec<u8>,
    entry: (u32, u8),
    /// Cost constant of the planner, fitted once at 100k documents.
    pub c: f32,
}
struct Visited {
    mark: Vec<u32>,
    epoch: u32,
}
impl Visited {
    fn reset(&mut self, n: usize) {
        if self.mark.len() < n {
            self.mark = vec![0; n];
            self.epoch = 0;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.mark.fill(0);
            self.epoch = 1;
        }
    }
    #[inline]
    fn add(&mut self, i: u32) -> bool {
        let m = &mut self.mark[i as usize];
        if *m == self.epoch {
            false
        } else {
            *m = self.epoch;
            true
        }
    }
}
thread_local! { static VIS: RefCell<Visited> = const { RefCell::new(Visited { mark: vec![], epoch: 0 }) }; }
const NONE: u32 = u32::MAX;

/// Fixed-size best-k list.
struct Top {
    k: usize,
    h: BinaryHeap<Reverse<(i32, u32)>>,
}
impl Top {
    fn new(k: usize) -> Self {
        Self { k, h: BinaryHeap::with_capacity(k + 1) }
    }
    #[inline]
    fn worst(&self) -> i32 {
        if self.h.len() < self.k {
            i32::MIN
        } else {
            self.h.peek().unwrap().0 .0
        }
    }
    #[inline]
    fn push(&mut self, s: i32, i: u32) {
        if s > self.worst() || self.h.len() < self.k {
            self.h.push(Reverse((s, i)));
            if self.h.len() > self.k {
                self.h.pop();
            }
        }
    }
    fn sorted(self) -> Vec<(i32, u32)> {
        let mut v: Vec<_> = self.h.into_iter().map(|x| x.0).collect();
        v.sort_by(|a, b| b.cmp(a));
        v
    }
}

pub struct Query {
    pub q: Vec<i8>,
    pub b: Vec<u64>,
}
pub const SCALE: f32 = 127.0 / 0.35; // MiniLM-384 components rarely exceed 0.35; the tail clips

impl Index {
    pub fn query(v: &[f32]) -> Query {
        let mut q = vec![0; v.len()];
        quantize_i8(v, SCALE, &mut q);
        Query { q, b: binarize(v) }
    }
    #[inline]
    fn vec(&self, i: u32) -> &[i8] {
        &self.v[i as usize * self.dim..(i as usize + 1) * self.dim]
    }
    #[inline]
    fn sim(&self, q: &[i8], i: u32) -> i32 {
        dot_i8(q, self.vec(i))
    }
    #[inline]
    fn nb(&self, i: u32) -> impl Iterator<Item = u32> + '_ {
        self.l0[i as usize * self.m * 2..(i as usize + 1) * self.m * 2]
            .iter()
            .map(|x| x.load(Relaxed))
            .take_while(|x| *x != NONE)
    }

    pub fn build(data: &[f32], dim: usize, m: usize, efc: usize) -> Self {
        let n = data.len() / dim;
        let mut v = vec![0i8; n * dim];
        v.par_chunks_mut(dim).zip(data.par_chunks(dim)).for_each(|(o, x)| quantize_i8(x, SCALE, o));
        let bw = dim.div_ceil(64);
        let b: Vec<u64> = data.par_chunks(dim).flat_map_iter(binarize).collect();
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let ml = 1.0 / (m as f64).ln();
        let lvl: Vec<u8> = (0..n).map(|_| ((-r.random::<f64>().max(1e-12).ln() * ml) as u8).min(8)).collect();
        let l0 = (0..n * m * 2).map(|_| AtomicU32::new(NONE)).collect();
        let mut ix = Self { n, dim, v, b, bw, m, l0, up: vec![], lvl, entry: (0, 0), c: 12.0 };
        // Upper layers hold about n/m nodes, so they are built first and sequentially seed the base layer.
        let locks: Vec<Mutex<()>> = (0..4096).map(|_| Mutex::new(())).collect();
        let upper: Vec<Mutex<Vec<Vec<u32>>>> = ix.lvl.iter().map(|l| Mutex::new(vec![vec![]; *l as usize])).collect();
        let top = (0..n).max_by_key(|i| ix.lvl[*i]).unwrap_or(0) as u32;
        ix.entry = (top, ix.lvl[top as usize]);
        let ins = |i: u32| {
            if i == top {
                return;
            }
            let q = ix.vec(i);
            let (mut e, el) = ix.entry;
            let l = ix.lvl[i as usize];
            for y in (l + 1..=el).rev() {
                loop {
                    let s = ix.sim(q, e);
                    let ns = upper[e as usize].lock()[y as usize - 1].clone();
                    match ns.into_iter().map(|x| (ix.sim(q, x), x)).max() {
                        Some((t, x)) if t > s => e = x,
                        _ => break,
                    }
                }
            }
            for y in (0..=l.min(el)).rev() {
                let c = ix.layer(q, e, efc, |x, f| {
                    if y == 0 {
                        ix.nb(x).for_each(f)
                    } else {
                        upper[x as usize].lock()[y as usize - 1].clone().into_iter().for_each(f)
                    }
                });
                let sel = ix.select(&c, m);
                if let Some(b) = c.first() {
                    e = b.1;
                }
                if y == 0 {
                    let _g = locks[i as usize % 4096].lock();
                    for (k, x) in sel.iter().enumerate() {
                        ix.l0[i as usize * m * 2 + k].store(x.1, Relaxed);
                    }
                } else {
                    upper[i as usize].lock()[y as usize - 1] = sel.iter().map(|x| x.1).collect();
                }
                for &(s, x) in &sel {
                    if y == 0 {
                        let _g = locks[x as usize % 4096].lock();
                        let slot = &ix.l0[x as usize * m * 2..(x as usize + 1) * m * 2];
                        let k = slot.iter().take_while(|z| z.load(Relaxed) != NONE).count();
                        if slot[..k].iter().any(|z| z.load(Relaxed) == i) {
                            continue;
                        }
                        if k < slot.len() {
                            slot[k].store(i, Relaxed);
                        } else {
                            let mut c: Vec<(i32, u32)> = slot
                                .iter()
                                .map(|z| {
                                    let z = z.load(Relaxed);
                                    (ix.sim(ix.vec(x), z), z)
                                })
                                .collect();
                            c.push((s, i));
                            c.sort_by(|a, b| b.cmp(a));
                            let keep = ix.select(&c, m * 2);
                            for (j, z) in slot.iter().enumerate() {
                                z.store(keep.get(j).map_or(NONE, |v| v.1), Relaxed);
                            }
                        }
                    } else {
                        let mut g = upper[x as usize].lock();
                        let l = &mut g[y as usize - 1];
                        if !l.contains(&i) {
                            l.push(i);
                            if l.len() > m {
                                let mut c: Vec<_> = l.iter().map(|z| (ix.sim(ix.vec(x), *z), *z)).collect();
                                c.sort_by(|a, b| b.cmp(a));
                                *l = ix.select(&c, m).iter().map(|v| v.1).collect();
                            }
                        }
                    }
                }
            }
        };
        let mut ord: Vec<u32> = (0..n as u32).collect();
        ord.sort_by_key(|i| Reverse(ix.lvl[*i as usize]));
        let seed = ord.len().min(1000);
        ord[..seed].iter().for_each(|i| ins(*i));
        ord[seed..].par_iter().with_max_len(64).for_each(|i| ins(*i));
        let maxl = ix.lvl.iter().copied().max().unwrap_or(0) as usize;
        let mut up: Vec<Vec<(u32, Vec<u32>)>> = vec![vec![]; maxl];
        for (i, u) in upper.into_iter().enumerate() {
            for (y, l) in u.into_inner().into_iter().enumerate() {
                up[y].push((i as u32, l));
            }
        }
        ix.up = up;
        ix
    }
    /// Diversity heuristic from the HNSW paper, topped up with the nearest leftovers.
    fn select(&self, c: &[(i32, u32)], m: usize) -> Vec<(i32, u32)> {
        let mut o: Vec<(i32, u32)> = Vec::with_capacity(m);
        let mut rest = vec![];
        for &(s, x) in c {
            if o.len() >= m {
                break;
            }
            if o.iter().all(|y| self.sim(self.vec(x), y.1) < s) {
                o.push((s, x));
            } else {
                rest.push((s, x));
            }
        }
        for x in rest {
            if o.len() >= m {
                break;
            }
            o.push(x);
        }
        o
    }
    fn layer(&self, q: &[i8], e: u32, ef: usize, nb: impl Fn(u32, &mut dyn FnMut(u32))) -> Vec<(i32, u32)> {
        VIS.with_borrow_mut(|vis| {
            vis.reset(self.n);
            vis.add(e);
            let s = self.sim(q, e);
            let mut top = Top::new(ef);
            top.push(s, e);
            let mut c = BinaryHeap::from([(s, e)]);
            while let Some((s, x)) = c.pop() {
                if s < top.worst() {
                    break;
                }
                nb(x, &mut |y| {
                    if vis.add(y) {
                        let t = self.sim(q, y);
                        if t > top.worst() {
                            top.push(t, y);
                            c.push((t, y));
                        }
                    }
                });
            }
            top.sorted()
        })
    }
    fn descend(&self, q: &[i8]) -> u32 {
        let mut e = self.entry.0;
        for y in (0..self.entry.1 as usize).rev() {
            loop {
                let s = self.sim(q, e);
                let l = &self.up[y];
                let Ok(p) = l.binary_search_by_key(&e, |x| x.0) else { break };
                match l[p].1.iter().map(|x| (self.sim(q, *x), *x)).max() {
                    Some((t, x)) if t > s => e = x,
                    _ => break,
                }
            }
        }
        e
    }
    /// Readable-document count below which scanning beats walking. A scan costs r; a filtered walk must visit
    /// about c*ef*n/r nodes to collect ef readable ones. Setting them equal gives r* = sqrt(c*ef*n).
    /// c = 12 was measured with `aclsearch cross`; it stayed within 11.1-13.0 over 8x in corpus size and 4x in ef.
    pub fn crossover(&self, ef: usize) -> f32 {
        (self.c * ef as f32 * self.n as f32).sqrt()
    }
    /// Permission-aware top-k. Every path filters with `Acl::can_read`; a forbidden id can never be returned.
    pub fn search(&self, q: &Query, u: &Groups, acl: &Acl, k: usize, ef: usize, plan: Plan) -> Vec<(i32, u32)> {
        let plan = if plan == Plan::Auto {
            if (acl.bound(u) as f32) < self.crossover(ef) {
                Plan::Scan
            } else {
                Plan::InFilter
            }
        } else {
            plan
        };
        let mut r = match plan {
            Plan::PostFilter => self
                .layer(&q.q, self.descend(&q.q), ef.max(k), |x, f| self.nb(x).for_each(f))
                .into_iter()
                .filter(|x| acl.can_read(u, x.1))
                .collect(),
            Plan::InFilter => self.walk(&q.q, u, acl, ef.max(k), false),
            Plan::TwoHop => self.walk(&q.q, u, acl, ef.max(k), true),
            Plan::Scan => {
                let mut t = Top::new(k);
                acl.for_readable(u, |d| t.push(self.sim(&q.q, d), d));
                t.sorted()
            }
            Plan::BinaryScan => {
                let mut t = Top::new(ef.max(k * 20));
                acl.for_readable(u, |d| {
                    t.push(-(hamming(&q.b, &self.b[d as usize * self.bw..(d as usize + 1) * self.bw]) as i32), d)
                });
                let mut o = Top::new(k);
                for (_, d) in t.sorted() {
                    o.push(self.sim(&q.q, d), d);
                }
                o.sorted()
            }
            Plan::Auto => unreachable!(),
        };
        r.truncate(k);
        r
    }
    fn walk(&self, q: &[i8], u: &Groups, acl: &Acl, ef: usize, hop: bool) -> Vec<(i32, u32)> {
        let e = self.descend(q);
        VIS.with_borrow_mut(|vis| {
            vis.reset(self.n);
            vis.add(e);
            let s = self.sim(q, e);
            let mut top = Top::new(ef);
            if acl.can_read(u, e) {
                top.push(s, e);
            }
            let mut c = BinaryHeap::from([(s, e)]);
            while let Some((s, x)) = c.pop() {
                if top.h.len() >= ef && s < top.worst() {
                    break;
                }
                let visit = |y: u32, ok: bool, c: &mut BinaryHeap<(i32, u32)>, top: &mut Top| {
                    let t = self.sim(q, y);
                    if top.h.len() < ef || t > top.worst() {
                        c.push((t, y));
                        if ok {
                            top.push(t, y);
                        }
                    }
                };
                for y in self.nb(x) {
                    if !vis.add(y) {
                        continue;
                    }
                    let ok = acl.can_read(u, y);
                    if !hop || ok {
                        visit(y, ok, &mut c, &mut top);
                    } else {
                        for z in self.nb(y) {
                            if acl.can_read(u, z) && vis.add(z) {
                                visit(z, true, &mut c, &mut top);
                            }
                        }
                    }
                }
            }
            top.sorted()
        })
    }
    /// Bytes by part: int8 vectors, 1-bit codes, graph.
    pub fn bytes(&self) -> (usize, usize, usize) {
        (
            self.v.len(),
            self.b.len() * 8,
            self.l0.len() * 4 + self.up.iter().flatten().map(|x| 32 + 4 * x.1.len()).sum::<usize>(),
        )
    }
}

/// Step-by-step traces of the same code, for teaching and debugging. Not used by any search.
#[path = "explain.rs"]
pub mod explain;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acl::*;
    fn world(n: usize, seed: u64) -> (Vec<f32>, Acl, rand_chacha::ChaCha8Rng) {
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut v: Vec<f32> = (0..n * 32).map(|_| r.random::<f32>() - 0.5).collect();
        v.chunks_mut(32).for_each(ragcore::simd::normalize);
        let d: Vec<_> = (0..n)
            .map(|_| {
                (
                    (0..r.random_range(0..4)).map(|_| r.random_range(0..40)).collect(),
                    if r.random_bool(0.1) { vec![r.random_range(0..40)] } else { vec![] },
                )
            })
            .collect();
        (v, Acl::new(&d), r)
    }
    const PLANS: [Plan; 6] = [Plan::PostFilter, Plan::InFilter, Plan::TwoHop, Plan::Scan, Plan::BinaryScan, Plan::Auto];
    #[test]
    fn never_returns_a_forbidden_document() {
        for seed in 0..5 {
            let (v, acl, mut r) = world(3000, seed);
            let ix = Index::build(&v, 32, 8, 60);
            for _ in 0..200 {
                let mut u = [0; WORDS];
                for _ in 0..r.random_range(0..6) {
                    set(&mut u, r.random_range(0..40), true);
                }
                let q = Index::query(&v[r.random_range(0..3000) * 32..][..32]);
                for p in PLANS {
                    let x = ix.search(&q, &u, &acl, 10, 50, p);
                    assert!(x.iter().all(|y| acl.can_read(&u, y.1)), "{p:?} leaked");
                    let mut s: Vec<_> = x.iter().map(|y| y.1).collect();
                    s.sort();
                    s.dedup();
                    assert_eq!(s.len(), x.len(), "{p:?} duplicate");
                    if u == [0; WORDS] {
                        assert!(x.is_empty());
                    }
                }
            }
        }
    }
    /// The permission code itself, checked against a plain set-based version that shares none of it.
    #[test]
    fn permissions_match_a_naive_version() {
        use std::collections::HashSet;
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(4);
        for _ in 0..20 {
            let d: Vec<(Vec<u16>, Vec<u16>)> = (0..500)
                .map(|_| {
                    (
                        (0..r.random_range(0..5)).map(|_| r.random_range(0..1024)).collect(),
                        (0..r.random_range(0..3)).map(|_| r.random_range(0..1024)).collect(),
                    )
                })
                .collect();
            let acl = Acl::new(&d);
            for _ in 0..50 {
                let g: HashSet<u16> = (0..r.random_range(0..400)).map(|_| r.random_range(0..1024)).collect();
                let mut u = [0; WORDS];
                for x in &g {
                    set(&mut u, *x, true);
                }
                let want: Vec<u32> = (0..500u32)
                    .filter(|i| {
                        let (a, n) = &d[*i as usize];
                        a.iter().any(|x| g.contains(x)) && !n.iter().any(|x| g.contains(x))
                    })
                    .collect();
                let mut got = vec![];
                acl.for_readable(&u, |d| got.push(d));
                got.sort();
                assert_eq!(got, want);
                assert_eq!((0..500).filter(|d| acl.can_read(&u, *d)).collect::<Vec<_>>(), want);
                assert!(acl.bound(&u) >= want.len());
            }
        }
    }
    #[test]
    fn scan_is_exact_and_graph_is_close() {
        let (v, acl, mut r) = world(4000, 9);
        let ix = Index::build(&v, 32, 16, 100);
        let (mut hit, mut tot) = (0, 0);
        for _ in 0..100 {
            let mut u = [0; WORDS];
            for g in 0..20 {
                set(&mut u, g, true);
            }
            let q = Index::query(&v[r.random_range(0..4000) * 32..][..32]);
            let mut t: Vec<(i32, u32)> =
                (0..4000).filter(|d| acl.can_read(&u, *d)).map(|d| (ix.sim(&q.q, d), d)).collect();
            t.sort_by(|a, b| b.cmp(a));
            t.truncate(10);
            let s = ix.search(&q, &u, &acl, 10, 0, Plan::Scan);
            assert_eq!(s.iter().map(|x| x.0).collect::<Vec<_>>(), t.iter().map(|x| x.0).collect::<Vec<_>>());
            let g = ix.search(&q, &u, &acl, 10, 100, Plan::InFilter);
            hit += g.iter().filter(|x| t.contains(x)).count();
            tot += 10;
        }
        assert!(hit * 100 >= tot * 95, "graph recall {hit}/{tot}");
    }
    #[test]
    fn revocation_applies_to_the_next_search() {
        let (v, acl, _) = world(2000, 3);
        let ix = Index::build(&v, 32, 8, 60);
        let dir = Directory::new(1);
        dir.grant(0, 5);
        let q = Index::query(&v[..32]);
        assert!(!ix.search(&q, &dir.get(0), &acl, 10, 50, Plan::Auto).is_empty());
        dir.revoke(0, 5);
        assert!(ix.search(&q, &dir.get(0), &acl, 10, 50, Plan::Auto).is_empty());
    }
}
