use super::*;
/// One popped candidate of a walk: (node, similarity, readable, similarities computed so far, results kept, worst kept)
pub type Step = (u32, i32, bool, usize, usize, i32);
pub struct Walk {
    /// (layer, node, similarity) on the way down
    pub down: Vec<(usize, u32, i32)>,
    pub steps: Vec<Step>,
    pub computed: usize,
    pub allowed: usize,
    pub top: Vec<(i32, u32)>,
}
/// (node, similarity, taken, for a rejected one: the already chosen node that is closer to it, and how close)
pub type Choice = (u32, i32, bool, Option<(u32, i32)>);
impl Index {
    pub fn level(&self, i: u32) -> u8 {
        self.lvl[i as usize]
    }
    pub fn degree(&self, i: u32) -> usize {
        self.nb(i).count()
    }
    pub fn neighbors(&self, i: u32) -> Vec<u32> {
        self.nb(i).collect()
    }
    pub fn similarity(&self, a: u32, b: u32) -> i32 {
        self.sim(self.vec(a), b)
    }
    pub fn node_query(&self, i: u32) -> Vec<i8> {
        self.vec(i).to_vec()
    }
    /// The filtered walk of `search`, with notes. `allow` = None walks without permissions.
    pub fn explain(&self, q: &[i8], who: Option<(&Groups, &Acl)>, ef: usize) -> Walk {
        let can = |y: u32| who.is_none_or(|(u, a)| a.can_read(u, y));
        let mut w = Walk { down: vec![], steps: vec![], computed: 0, allowed: 0, top: vec![] };
        let mut e = self.entry.0;
        w.down.push((self.entry.1 as usize, e, self.sim(q, e)));
        for y in (0..self.entry.1 as usize).rev() {
            loop {
                let s = self.sim(q, e);
                let l = &self.up[y];
                let Ok(p) = l.binary_search_by_key(&e, |x| x.0) else { break };
                w.computed += l[p].1.len();
                match l[p].1.iter().map(|x| (self.sim(q, *x), *x)).max() {
                    Some((t, x)) if t > s => {
                        e = x;
                        w.down.push((y + 1, e, t));
                    }
                    _ => break,
                }
            }
        }
        let mut vis = Visited { mark: vec![], epoch: 0 };
        vis.reset(self.n);
        vis.add(e);
        let s = self.sim(q, e);
        let mut top = Top::new(ef);
        if can(e) {
            top.push(s, e);
        }
        let mut c = BinaryHeap::from([(s, e)]);
        while let Some((s, x)) = c.pop() {
            w.steps.push((x, s, can(x), w.computed, top.h.len(), top.worst()));
            if top.h.len() >= ef && s < top.worst() {
                break;
            }
            for y in self.nb(x) {
                if !vis.add(y) {
                    continue;
                }
                let t = self.sim(q, y);
                w.computed += 1;
                let ok = can(y);
                w.allowed += ok as usize;
                if top.h.len() < ef || t > top.worst() {
                    c.push((t, y));
                    if ok {
                        top.push(t, y);
                    }
                }
            }
        }
        w.top = top.sorted();
        w
    }
    /// The neighbour choice of `select`, with reasons.
    pub fn explain_select(&self, c: &[(i32, u32)], m: usize) -> Vec<Choice> {
        let (mut o, mut r): (Vec<(i32, u32)>, Vec<Choice>) = (vec![], vec![]);
        for &(s, x) in c {
            if o.len() >= m {
                break;
            }
            let close = o.iter().map(|y| (self.sim(self.vec(x), y.1), y.1)).find(|y| y.0 >= s);
            r.push((x, s, close.is_none(), close.map(|y| (y.1, y.0))));
            if close.is_none() {
                o.push((s, x));
            }
        }
        r
    }
}
