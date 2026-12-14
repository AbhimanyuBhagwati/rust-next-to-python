//! Traces for the video lessons: one insertion, searches at several access levels, permission counts, kernel speed.
use aclsearch::{acl::*, index::*, world};
use ragcore::{simd::*, vecfile::VecFile};
use rand::{Rng, SeedableRng};
use serde_json::json;
use std::{hint::black_box, path::Path, time::Instant};
fn main() -> anyhow::Result<()> {
    let n = 100_000;
    let f = VecFile::<f32>::open(Path::new("data/wiki/base.vec"))?;
    let qf = VecFile::<f32>::open(Path::new("data/wiki/queries.vec"))?;
    let d = f.dim;
    let base = &f.all()[..n * d];
    let txt: Vec<(String, String)> = std::fs::read_to_string("data/wiki/titles.jsonl")?.lines().take(n).map(|l| serde_json::from_str(l).unwrap()).collect();
    let ix = Index::build(base, d, 16, 120);
    let name = |i: u32| json!([i, txt[i as usize].0, txt[i as usize].1.chars().take(110).collect::<String>()]);
    let mut lv = vec![0usize; 10];
    (0..n as u32).for_each(|i| lv[ix.level(i) as usize] += 1);
    let mut dg = vec![0usize; 33];
    (0..n as u32).for_each(|i| dg[ix.degree(i)] += 1);
    // an article people know, on the ground floor, whose neighbour choice rejects some close ones
    let want = std::env::args().nth(1).unwrap_or("Volcano".into());
    let show: usize = std::env::args().nth(2).and_then(|x| x.parse().ok()).unwrap_or(7);
    if show == 999 { // list what each example question finds, to choose a clear one
        for i in 0..100 { let w = ix.explain(&Index::query(qf.row(i)).q, None, 100); println!("{i}: {}", w.top.iter().take(6).map(|x| format!("{} {}", txt[x.1 as usize].0, x.0)).collect::<Vec<_>>().join(" | ")); }
        return Ok(());
    }
    let me = (0..n as u32).find(|i| txt[*i as usize].0 == want).unwrap();
    let q = ix.node_query(me);
    let w = ix.explain(&q, None, 120);
    let cand: Vec<(i32, u32)> = w.top.iter().copied().filter(|x| x.1 != me).collect();
    let ch = ix.explain_select(&cand, 16);
    let insert = json!({"node":name(me),"level":ix.level(me),"computed":w.computed,"popped":w.steps.len(),
        "candidates":cand.iter().map(|x| x.1).collect::<Vec<_>>(),"down":w.down.iter().map(|x| json!([x.0,name(x.1),x.2])).collect::<Vec<_>>(),
        "choices":ch.iter().map(|x| json!({"node":name(x.0),"sim":x.1,"taken":x.2,"because":x.3.map(|y| json!([name(y.0),y.1]))})).collect::<Vec<_>>(),
        "final":ix.neighbors(me).into_iter().map(name).collect::<Vec<_>>()});
    // searches with permissions
    let acl = world::acl(base, d, 0.0, 5);
    let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(3);
    let mut walks = vec![];
    for s in [1.0, 0.3, 0.1, 0.03, 0.01, 0.003] {
        let (mut comp, mut pop, mut rd, mut bd, mut ng, mut ms, mut sc) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut one = None;
        for i in 0..100 {
            let u = world::user(&acl, s, &mut r);
            let q = Index::query(qf.row(i));
            let w = ix.explain(&q.q, Some((&u, &acl)), 100);
            let real = ix.search(&q, &u, &acl, 10, 100, Plan::InFilter);
            assert_eq!(w.top.iter().take(10).map(|x| x.0).collect::<Vec<_>>(), real.iter().map(|x| x.0).collect::<Vec<_>>());
            let t = Instant::now();
            black_box(ix.search(&q, &u, &acl, 10, 100, Plan::InFilter));
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            let t = Instant::now();
            black_box(ix.search(&q, &u, &acl, 10, 100, Plan::Scan));
            sc.push(t.elapsed().as_secs_f64() * 1e3);
            let mut c = 0;
            acl.for_readable(&u, |_| c += 1);
            comp.push(w.computed as f64);
            pop.push(w.steps.len() as f64);
            rd.push(c as f64);
            bd.push(acl.bound(&u) as f64);
            ng.push(u.iter().map(|x| x.count_ones()).sum::<u32>() as f64);
            if i == show {
                one = Some(json!({"steps":w.steps.iter().take(400).map(|x| json!([x.1,x.2,x.3,x.4,x.5,x.0])).collect::<Vec<_>>(),"first":w.steps.iter().take(8).map(|x| name(x.0)).collect::<Vec<_>>(),"top":w.top.iter().take(10).map(|x| json!([x.0,name(x.1)])).collect::<Vec<_>>()}));
            }
        }
        let m = |v: &[f64]| ragcore::stats::percentile(v, 50.0);
        walks.push(json!({"access":s,"computed":m(&comp),"popped":m(&pop),"readable":m(&rd),"bound":m(&bd),"groups":m(&ng),"ms":m(&ms),"scan_ms":m(&sc),"one":one}));
    }
    // kernels: one query against many rows, small enough for the cache and far larger than it
    let v8: Vec<i8> = { let mut o = vec![0i8; n * d]; o.chunks_mut(d).zip(base.chunks(d)).for_each(|(o, x)| quantize_i8(x, SCALE, o)); o };
    let bits: Vec<u64> = base.chunks(d).flat_map(binarize).collect();
    let q = qf.row(0);
    let mut q8 = vec![0i8; d];
    quantize_i8(q, SCALE, &mut q8);
    let qb = binarize(q);
    let time = |g: &dyn Fn() -> f64, rows: usize, reps: usize| { g(); let mut b = f64::MAX; for _ in 0..5 { let t = Instant::now(); for _ in 0..reps { black_box(g()); } b = b.min(t.elapsed().as_secs_f64() * 1e9 / (rows * reps) as f64); } b };
    let mut k = vec![];
    for (label, rows, reps) in [("cache", 64usize, 2000usize), ("memory", n, 3)] {
        k.push(json!({"where":label,"rows":rows,
            "f32_scalar":time(&|| base[..rows*d].chunks_exact(d).map(|x| dot_f32_scalar(black_box(q), x) as f64).sum(), rows, reps),
            "f32_neon":time(&|| base[..rows*d].chunks_exact(d).map(|x| dot_f32(black_box(q), x) as f64).sum(), rows, reps),
            "i8_scalar":time(&|| v8[..rows*d].chunks_exact(d).map(|x| dot_i8_scalar(black_box(&q8), x) as f64).sum(), rows, reps),
            "i8_sdot":time(&|| v8[..rows*d].chunks_exact(d).map(|x| dot_i8(black_box(&q8), x) as f64).sum(), rows, reps),
            "hamming":time(&|| bits[..rows*d.div_ceil(64)].chunks_exact(d.div_ceil(64)).map(|x| hamming(black_box(&qb), x) as f64).sum(), rows, reps)}));
    }
    let (mut e, mut clip) = (vec![], 0usize);
    for _ in 0..20000 {
        let (a, b) = (r.random_range(0..n), r.random_range(0..n));
        let (x, y) = (&base[a * d..(a + 1) * d], &base[b * d..(b + 1) * d]);
        e.push((dot_f32(x, y) as f64 - dot_i8(&v8[a * d..(a + 1) * d], &v8[b * d..(b + 1) * d]) as f64 / (SCALE * SCALE) as f64).abs());
    }
    base.iter().for_each(|x| clip += (x.abs() > 127.0 / SCALE) as usize);
    let best = ix.search(&Index::query(q), &[u64::MAX; WORDS], &acl, 1, 200, Plan::PostFilter);
    let j = best.first().map(|x| x.1 as usize).unwrap_or(0);
    let quant = json!({"scale":SCALE,"clipped_share":clip as f64 / base.len() as f64,"mean_error":ragcore::stats::mean(&e),"p99_error":ragcore::stats::percentile(&e, 99.0),
        "query":&q[..8],"query8":&q8[..8],"doc":&base[j*d..j*d+8],"doc8":&v8[j*d..j*d+8],"dot":dot_f32(q,&base[j*d..(j+1)*d]),"dot8":dot_i8(&q8,&v8[j*d..(j+1)*d]),"doc_name":name(j as u32),
        "hamming":hamming(&qb,&bits[j*d.div_ceil(64)..(j+1)*d.div_ceil(64)])});
    println!("{}", serde_json::to_string(&json!({"n":n,"crossover":ix.crossover(100),"levels":lv,"degrees":dg,"insert":insert,"walks":walks,"kernels":k,"quant":quant,"acl_bytes":acl.bytes()}))?);
    Ok(())
}
