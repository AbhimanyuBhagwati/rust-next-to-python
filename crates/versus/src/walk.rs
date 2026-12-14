//! The permission-aware graph walk on plain arrays, so that Rust and Python can read the same files.
use ragcore::simd::dot_i8;
use std::{cmp::Reverse, collections::BinaryHeap};
pub const NONE: u32 = u32::MAX;
pub struct Graph<'a> {
    pub dim: usize,
    pub slots: usize,
    pub vec: &'a [i8],
    pub nb: &'a [u32],
    /// row starts and group numbers: document d is open to `allow[off[d]..off[d + 1]]`
    pub off: &'a [u32],
    pub allow: &'a [u16],
    pub deny_off: &'a [u32],
    pub deny: &'a [u16],
}
impl Graph<'_> {
    pub fn n(&self) -> usize {
        self.off.len() - 1
    }
    #[inline]
    pub fn can_read(&self, u: &[u64; 16], d: u32) -> bool {
        let d = d as usize;
        let has = |g: &u16| u[*g as usize / 64] >> (g % 64) & 1 == 1;
        self.allow[self.off[d] as usize..self.off[d + 1] as usize].iter().any(has)
            && !self.deny[self.deny_off[d] as usize..self.deny_off[d + 1] as usize].iter().any(has)
    }
    #[inline]
    fn sim(&self, q: &[i8], i: u32) -> i32 {
        dot_i8(q, &self.vec[i as usize * self.dim..][..self.dim])
    }
    /// Walk from `e`; keep the `ef` best documents that `ok` accepts. Returns them best first, and how many it compared.
    pub fn walk(&self, q: &[i8], e: u32, ef: usize, seen: &mut Vec<bool>, ok: impl Fn(u32) -> bool) -> (Vec<(i32, u32)>, usize) {
        seen.clear();
        seen.resize(self.n(), false);
        seen[e as usize] = true;
        let s = self.sim(q, e);
        let mut count = 1;
        let mut best = BinaryHeap::new(); // smallest kept score on top
        if ok(e) {
            best.push(Reverse((s, e)));
        }
        let mut todo = BinaryHeap::from([(s, e)]); // most promising on top
        while let Some((s, x)) = todo.pop() {
            if best.len() >= ef && s < best.peek().unwrap().0 .0 {
                break;
            }
            for &y in &self.nb[x as usize * self.slots..][..self.slots] {
                if y == NONE {
                    break;
                }
                if std::mem::replace(&mut seen[y as usize], true) {
                    continue;
                }
                let t = self.sim(q, y);
                count += 1;
                if best.len() < ef || t > best.peek().unwrap().0 .0 {
                    todo.push((t, y));
                    if ok(y) {
                        best.push(Reverse((t, y)));
                        if best.len() > ef {
                            best.pop();
                        }
                    }
                }
            }
        }
        let mut v: Vec<_> = best.into_iter().map(|x| x.0).collect();
        v.sort_by(|a, b| b.cmp(a));
        (v, count)
    }
}
pub fn groups(v: &[u16]) -> [u64; 16] {
    let mut u = [0; 16];
    v.iter().for_each(|g| u[*g as usize / 64] |= 1 << (g % 64));
    u
}
