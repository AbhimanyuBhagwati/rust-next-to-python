use aclsearch::{acl::*, index::*, world};
use clap::{Parser, Subcommand};
use ragcore::{
    simd::dot_f32,
    stats::{mean, percentile},
    vecfile::VecFile,
};
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    time::{Duration, Instant},
};
#[derive(Parser)]
struct A {
    #[command(subcommand)]
    c: C,
    #[arg(long, default_value = "data/wiki", global = true)]
    dir: PathBuf,
    #[arg(long, default_value_t = 1_000_000, global = true)]
    n: usize,
    #[arg(long, global = true, default_value = "/dev/null")]
    out: PathBuf,
}
#[derive(Subcommand)]
enum C {
    /// Recall, latency and throughput of every strategy against how much a user can read
    Sweep {
        #[arg(long, value_delimiter = ',', default_value = "0,0.7")]
        rho: Vec<f64>,
        #[arg(long, default_value_t = 300)]
        queries: usize,
        #[arg(long, default_value_t = 100)]
        ef: usize,
    },
    /// Mixed users on all cores while access is being revoked; every result is re-checked
    Stress {
        #[arg(long, default_value_t = 60)]
        seconds: u64,
    },
    /// Find where the filtered walk starts to beat the scan, at several corpus sizes and beam widths
    Cross {
        #[arg(long, value_delimiter = ',', default_value = "125000,250000,500000,1000000")]
        sizes: Vec<usize>,
        #[arg(long, value_delimiter = ',', default_value = "50,100,200")]
        efs: Vec<usize>,
        #[arg(long, default_value_t = 60)]
        queries: usize,
    },
    /// Export the permission world so the Python baselines answer the same queries
    Export {
        #[arg(long, default_value_t = 300)]
        queries: usize,
    },
}
const SEL: [f64; 8] = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0];
fn truth(b: &[f32], dim: usize, q: &[f32], u: &Groups, acl: &Acl) -> Vec<f32> {
    let mut s: Vec<f32> = vec![];
    acl.for_readable(u, |d| s.push(dot_f32(q, &b[d as usize * dim..(d as usize + 1) * dim])));
    s.sort_by(|a, b| b.total_cmp(a));
    s.truncate(10);
    s
}
fn main() -> anyhow::Result<()> {
    let a = A::parse();
    let bf = VecFile::<f32>::open(&a.dir.join("base.vec"))?;
    let qf = VecFile::<f32>::open(&a.dir.join("queries.vec"))?;
    let dim = bf.dim;
    let n = a.n.min(bf.rows);
    let base = &bf.all()[..n * dim];
    let save = |v: &serde_json::Value| -> anyhow::Result<()> {
        if a.out != Path::new("/dev/null") {
            std::fs::write(&a.out, serde_json::to_string_pretty(v)?)?;
        }
        Ok(())
    };
    if let C::Export { queries } = a.c {
        let acl = world::acl(base, dim, 0.0, 5);
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let mut v = vec![];
        for s in SEL {
            for q in 0..queries {
                let u = world::user(&acl, s, &mut r);
                let mut ids = vec![];
                if q < 100 {
                    acl.for_readable(&u, |d| ids.push(d));
                    ids.sort();
                }
                v.push((s, q, ids));
            }
        }
        let mut w = std::io::BufWriter::new(std::fs::File::create(&a.out)?);
        use std::io::Write;
        for (s, q, ids) in v.iter().filter(|x| x.1 < 100) {
            w.write_all(&s.to_le_bytes())?;
            w.write_all(&(*q as u32).to_le_bytes())?;
            w.write_all(&(ids.len() as u32).to_le_bytes())?;
            for i in ids {
                w.write_all(&i.to_le_bytes())?;
            }
        }
        return Ok(());
    }
    if let C::Cross { sizes, efs, queries } = &a.c {
        let mut out = vec![];
        for &n in sizes {
            let b = &bf.all()[..n * dim];
            let ix = Index::build(b, dim, 16, 120);
            let acl = world::acl(b, dim, 0.0, 5);
            let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(77);
            for &ef in efs {
                let mut pts: Vec<(f64, f64, f64)> = vec![];
                for j in 0..12 {
                    let s = 0.008 * 1.35f64.powi(j);
                    let us: Vec<Groups> = (0..*queries).map(|_| world::user(&acl, s, &mut r)).collect();
                    let mut reads = vec![];
                    let mut tm = [vec![], vec![]];
                    for (i, u) in us.iter().enumerate() {
                        let q = Index::query(qf.row(i));
                        let mut c = 0usize;
                        acl.for_readable(u, |_| c += 1);
                        reads.push(c as f64 / n as f64);
                        for (k, p) in [Plan::Scan, Plan::InFilter].into_iter().enumerate() {
                            let t = Instant::now();
                            std::hint::black_box(ix.search(&q, u, &acl, 10, ef, p));
                            tm[k].push(t.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    pts.push((percentile(&reads, 50.0), percentile(&tm[0], 50.0), percentile(&tm[1], 50.0)));
                }
                // scan grows as p and walk falls as 1/p, so the log ratio is a straight line; its zero is the crossover
                let (x, y): (Vec<f64>, Vec<f64>) = pts.iter().map(|p| (p.0.ln(), (p.1 / p.2).ln())).unzip();
                let (mx, my) = (mean(&x), mean(&y));
                let k = x.iter().zip(&y).map(|(a, b)| (a - mx) * (b - my)).sum::<f64>()
                    / x.iter().map(|a| (a - mx).powi(2)).sum::<f64>();
                let cross = (mx - my / k).exp();
                let c = cross * cross * n as f64 / ef as f64;
                let at = {
                    let (a, b) = pts
                        .iter()
                        .map(|p| ((p.1 / p.2).ln().abs(), p.1.min(p.2)))
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .unwrap();
                    let _ = a;
                    b
                };
                println!(
                    "n {n:8} ef {ef:4} crossover {:.2}% slope {k:.2} c {c:.1} latency there {at:.2}ms",
                    cross * 100.0
                );
                out.push(
                    serde_json::json!({"n":n,"ef":ef,"crossover":cross,"slope":k,"c":c,"worst_ms":at,"points":pts}),
                );
            }
        }
        save(&serde_json::json!(out))?;
        return Ok(());
    }
    let t = Instant::now();
    let ix = Index::build(base, dim, 16, 120);
    let build = t.elapsed().as_secs_f64();
    let (v, b, g) = ix.bytes();
    println!(
        "built {n} in {build:.1}s  int8 {:.0}MB  1-bit {:.0}MB  graph {:.0}MB  (float32 would be {:.0}MB)",
        v as f64 / 1e6,
        b as f64 / 1e6,
        g as f64 / 1e6,
        (n * dim * 4) as f64 / 1e6
    );
    match a.c {
        C::Export { .. } | C::Cross { .. } => unreachable!(),
        C::Sweep { rho, queries, ef } => {
            let mut rows = vec![];
            let cores = rayon::current_num_threads();
            for rh in rho {
                let acl = world::acl(base, dim, rh, 5);
                println!("\nrho {rh}: permissions take {:.1}MB", acl.bytes() as f64 / 1e6);
                let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(42);
                for s in SEL {
                    let us: Vec<Groups> = (0..queries).map(|_| world::user(&acl, s, &mut r)).collect();
                    let tr: Vec<Vec<f32>> =
                        (0..queries).into_par_iter().map(|i| truth(base, dim, qf.row(i), &us[i], &acl)).collect();
                    let real = mean(
                        &us.par_iter()
                            .map(|u| {
                                let mut c = 0usize;
                                acl.for_readable(u, |_| c += 1);
                                c as f64 / n as f64
                            })
                            .collect::<Vec<_>>(),
                    );
                    let qs: Vec<Query> = (0..queries).map(|i| Index::query(qf.row(i))).collect();
                    for (p, e) in [
                        (Plan::PostFilter, ef),
                        (Plan::PostFilter, 1000),
                        (Plan::InFilter, ef),
                        (Plan::TwoHop, ef),
                        (Plan::Scan, 0),
                        (Plan::BinaryScan, 400),
                        (Plan::Auto, ef),
                    ] {
                        for i in 0..20 {
                            ix.search(&qs[i], &us[i], &acl, 10, e, p);
                        }
                        let m = if p == Plan::InFilter && s < 0.001 { queries.min(60) } else { queries }; // these walk the whole graph
                        let (mut lat, mut rec, mut short, mut leak) = (vec![], vec![], 0, 0);
                        for i in 0..m {
                            let t = Instant::now();
                            let x = ix.search(&qs[i], &us[i], &acl, 10, e, p);
                            lat.push(t.elapsed().as_secs_f64() * 1e3);
                            let tr = &tr[i];
                            if tr.is_empty() {
                                continue;
                            }
                            let cut = tr[tr.len() - 1] - 1e-6;
                            rec.push(
                                x.iter().filter(|y| dot_f32(qf.row(i), bf.row(y.1 as usize)) >= cut).count() as f64
                                    / tr.len() as f64,
                            );
                            short += (x.len() < tr.len()) as usize;
                            leak += x.iter().filter(|y| !acl.can_read(&us[i], y.1)).count();
                        }
                        let t = Instant::now();
                        let total = (m * 4).max(cores * 8);
                        (0..total).into_par_iter().for_each(|i| {
                            std::hint::black_box(ix.search(&qs[i % m], &us[i % m], &acl, 10, e, p));
                        });
                        let qps = total as f64 / t.elapsed().as_secs_f64();
                        println!("sel {:8.4}% {:11} ef {e:4} recall {:.3} short {:5.1}% p50 {:8.3}ms p99 {:8.3}ms qps {:8.0} leaks {leak}", real * 100.0, format!("{p:?}"), mean(&rec), 100.0 * short as f64 / m as f64, percentile(&lat, 50.0), percentile(&lat, 99.0), qps);
                        rows.push(serde_json::json!({"n":n,"rho":rh,"target":s,"selectivity":real,"plan":p,"ef":e,"recall":mean(&rec),"short":short as f64 / m as f64,"p50_ms":percentile(&lat,50.0),"p99_ms":percentile(&lat,99.0),"qps":qps,"leaks":leak,"queries":m}));
                    }
                }
            }
            save(
                &serde_json::json!({"n":n,"build_s":build,"int8_bytes":v,"binary_bytes":b,"graph_bytes":g,"peak_rss_mb":ragcore::mem::peak_rss_mb(),"rows":rows}),
            )?;
        }
        C::Stress { seconds } => {
            let acl = world::acl(base, dim, 0.7, 5);
            let nu = 100_000;
            let dir = Directory::new(nu);
            let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(9);
            for u in 0..nu {
                for _ in 0..r.random_range(1..20) {
                    dir.grant(u, r.random_range(0..world::GROUPS as u16));
                }
            }
            let (stop, done, res, leaks, rev, stale) = (
                AtomicBool::new(false),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            );
            let cores = std::thread::available_parallelism()?.get();
            let lats = parking_lot::Mutex::new(vec![]);
            std::thread::scope(|s| {
                for t in 0..cores - 1 {
                    let (ix, acl, dir, qf, stop, done, res, leaks, lats) =
                        (&ix, &acl, &dir, &qf, &stop, &done, &res, &leaks, &lats);
                    s.spawn(move || {
                        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(t as u64);
                        let mut l = vec![];
                        while !stop.load(Relaxed) {
                            let u = dir.get(r.random_range(0..nu));
                            let q = Index::query(qf.row(r.random_range(0..qf.rows)));
                            let t = Instant::now();
                            let x = ix.search(&q, &u, acl, 10, 100, Plan::Auto);
                            l.push(t.elapsed().as_secs_f64() * 1e3);
                            done.fetch_add(1, Relaxed);
                            res.fetch_add(x.len() as u64, Relaxed);
                            leaks.fetch_add(x.iter().filter(|y| !acl.can_read(&u, y.1)).count() as u64, Relaxed);
                        }
                        lats.lock().extend(l);
                    });
                }
                // One writer keeps removing groups, then searches as that user and looks for anything only that group allowed.
                let (ix, acl, dir, qf, stop, rev, stale) = (&ix, &acl, &dir, &qf, &stop, &rev, &stale);
                s.spawn(move || {
                    let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(99);
                    while !stop.load(Relaxed) {
                        let u = r.random_range(0..nu);
                        let g = r.random_range(0..world::GROUPS as u16);
                        dir.grant(u, g);
                        dir.revoke(u, g);
                        let now = dir.get(u);
                        let q = Index::query(qf.row(r.random_range(0..qf.rows)));
                        let x = ix.search(&q, &dir.get(u), acl, 10, 100, Plan::Auto);
                        stale.fetch_add(x.iter().filter(|y| !acl.can_read(&now, y.1)).count() as u64, Relaxed);
                        rev.fetch_add(1, Relaxed);
                    }
                });
                std::thread::sleep(Duration::from_secs(seconds));
                stop.store(true, Relaxed);
            });
            let l = lats.into_inner();
            let j = serde_json::json!({"n":n,"users":nu,"threads":cores,"seconds":seconds,"searches":done.into_inner(),"results_checked":res.into_inner(),"leaks":leaks.into_inner(),"revocations":rev.into_inner(),"stale_results":stale.into_inner(),"qps":l.len() as f64 / seconds as f64,"p50_ms":percentile(&l,50.0),"p99_ms":percentile(&l,99.0),"p999_ms":percentile(&l,99.9),"peak_rss_mb":ragcore::mem::peak_rss_mb(),"directory_mb":nu as f64 * 136.0 / 1e6});
            println!("{}", serde_json::to_string_pretty(&j)?);
            save(&j)?;
        }
    }
    Ok(())
}
