//! Synthetic permissions over real vectors. Group sizes follow a power law; with probability `rho` a
//! document's group is drawn from its topic's own groups, so permissions and meaning are correlated.
use crate::acl::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
pub const GROUPS: usize = 1000;
pub fn acl(data: &[f32], dim: usize, rho: f64, seed: u64) -> Acl {
    let mut r = ChaCha8Rng::seed_from_u64(seed);
    let n = data.len() / dim;
    let cent: Vec<usize> = (0..100).map(|_| r.random_range(0..n)).collect();
    let topic: Vec<usize> = data
        .par_chunks(dim)
        .map(|x| {
            (0..100)
                .max_by(|a, b| {
                    let f = |c: &usize| ragcore::simd::dot_f32(x, &data[cent[*c] * dim..(cent[*c] + 1) * dim]);
                    f(a).total_cmp(&f(b))
                })
                .unwrap()
        })
        .collect();
    let mut cdf: Vec<f64> = (0..GROUPS).map(|i| 1.0 / (i + 1) as f64).collect();
    for i in 1..GROUPS {
        cdf[i] += cdf[i - 1];
    }
    let t = cdf[GROUPS - 1];
    let mut perm: Vec<u16> = (0..GROUPS as u16).collect();
    for i in (1..GROUPS).rev() {
        perm.swap(i, r.random_range(0..=i));
    }
    let docs: Vec<_> = topic
        .iter()
        .map(|c| {
            let g = (0..r.random_range(1..=3))
                .map(|_| {
                    if r.random_bool(rho) {
                        perm[c * 10 + r.random_range(0..10)]
                    } else {
                        perm[cdf.partition_point(|x| *x < r.random::<f64>() * t).min(GROUPS - 1)]
                    }
                })
                .collect();
            let d = if r.random_bool(0.01) { vec![r.random_range(0..GROUPS as u16)] } else { vec![] };
            (g, d)
        })
        .collect();
    Acl::new(&docs)
}
/// A user who can read roughly `target` of the corpus: add random groups that still fit until close enough.
pub fn user(acl: &Acl, target: f64, r: &mut ChaCha8Rng) -> Groups {
    let mut u = [0u64; WORDS];
    if target >= 1.0 {
        for g in 0..GROUPS {
            set(&mut u, g as u16, true);
        }
        return u;
    }
    let want = (target * acl.len() as f64) as usize;
    let mut have = 0;
    for _ in 0..20000 {
        if have * 10 >= want * 8 {
            break;
        }
        let g = r.random_range(0..GROUPS);
        let s = acl.post[g].len();
        if s > 0 && !has(&u, g as u16) && have + s <= want * 12 / 10 {
            set(&mut u, g as u16, true);
            have += s;
        }
    }
    if have == 0 {
        let g =
            (0..GROUPS).filter(|g| !acl.post[*g].is_empty()).min_by_key(|g| acl.post[*g].len().abs_diff(want)).unwrap();
        set(&mut u, g as u16, true);
    }
    u
}
