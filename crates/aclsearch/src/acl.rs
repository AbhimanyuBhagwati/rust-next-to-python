//! Permissions. A document lists the groups that may read it and the groups that may not.
//! A user is a set of groups. Deny always wins, and a document with no groups is readable by nobody.
use parking_lot::RwLock;
pub const WORDS: usize = 16; // 1,024 groups
pub type Groups = [u64; WORDS];
#[inline]
pub fn has(g: &Groups, x: u16) -> bool {
    g[x as usize / 64] >> (x % 64) & 1 == 1
}
#[inline]
pub fn set(g: &mut Groups, x: u16, on: bool) {
    let m = 1u64 << (x % 64);
    if on {
        g[x as usize / 64] |= m
    } else {
        g[x as usize / 64] &= !m
    }
}

/// Document permissions in compressed rows: about 8 bytes per document, shared by every user.
pub struct Acl {
    off: Vec<u32>,
    allow: Vec<u16>,
    deny: Vec<u16>,
    deny_off: Vec<u32>,
    pub post: Vec<Vec<u32>>,
}
impl Acl {
    pub fn new(docs: &[(Vec<u16>, Vec<u16>)]) -> Self {
        let (mut off, mut allow, mut deny_off, mut deny, mut post) =
            (vec![0], vec![], vec![0], vec![], vec![vec![]; WORDS * 64]);
        for (i, (a, d)) in docs.iter().enumerate() {
            let mut a = a.clone();
            a.sort();
            a.dedup();
            for g in &a {
                post[*g as usize].push(i as u32);
            }
            allow.extend(a);
            deny.extend(d);
            off.push(allow.len() as u32);
            deny_off.push(deny.len() as u32);
        }
        Self { off, allow, deny, deny_off, post }
    }
    pub fn len(&self) -> usize {
        self.off.len() - 1
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    #[inline]
    fn allow(&self, d: u32) -> &[u16] {
        &self.allow[self.off[d as usize] as usize..self.off[d as usize + 1] as usize]
    }
    /// The single place where access is decided. Every result passes through here.
    #[inline]
    pub fn can_read(&self, u: &Groups, d: u32) -> bool {
        self.allow(d).iter().any(|g| has(u, *g))
            && !self.deny[self.deny_off[d as usize] as usize..self.deny_off[d as usize + 1] as usize]
                .iter()
                .any(|g| has(u, *g))
    }
    /// Visit each readable document once, using only the user's own group lists.
    #[inline]
    pub fn for_readable(&self, u: &Groups, mut f: impl FnMut(u32)) {
        for w in 0..WORDS {
            let mut b = u[w];
            while b != 0 {
                let g = (w * 64) as u16 + b.trailing_zeros() as u16;
                b &= b - 1;
                for &d in &self.post[g as usize] {
                    // skip documents already seen through an earlier group
                    if self.allow(d).iter().find(|x| has(u, **x)) == Some(&g) && self.can_read(u, d) {
                        f(d);
                    }
                }
            }
        }
    }
    /// Upper bound on how many documents the user can read. Costs one addition per group.
    pub fn bound(&self, u: &Groups) -> usize {
        (0..WORDS * 64).filter(|g| has(u, *g as u16)).map(|g| self.post[g].len()).sum::<usize>().min(self.len())
    }
    /// The raw arrays: allow offsets, allowed groups, deny offsets, denied groups.
    pub fn parts(&self) -> (&[u32], &[u16], &[u32], &[u16]) {
        (&self.off, &self.allow, &self.deny_off, &self.deny)
    }
    pub fn bytes(&self) -> usize {
        4 * (self.off.len() + self.deny_off.len())
            + 2 * (self.allow.len() + self.deny.len())
            + self.post.iter().map(|p| 4 * p.len()).sum::<usize>()
    }
}
/// Live user directory. A search copies the 128-byte group set once, so a revocation applies to every search that starts after it.
pub struct Directory(Vec<RwLock<Groups>>);
impl Directory {
    pub fn new(n: usize) -> Self {
        Self((0..n).map(|_| RwLock::new([0; WORDS])).collect())
    }
    pub fn get(&self, u: usize) -> Groups {
        *self.0[u].read()
    }
    pub fn grant(&self, u: usize, g: u16) {
        set(&mut self.0[u].write(), g, true)
    }
    pub fn revoke(&self, u: usize, g: u16) {
        set(&mut self.0[u].write(), g, false)
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
