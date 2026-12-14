//! Rust side of the comparison. Every command prints one JSON line.
use ragcore::{mem::peak_rss_mb, simd::*, vecfile::VecFile};
use rand::SeedableRng;
use rayon::prelude::*;
use serde_json::json;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::Instant,
};
use versus::{text::*, walk::*};

/// Counts heap requests when the command asks for it.
struct Count;
static ON: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if ON.load(Relaxed) == 1 {
            CALLS.fetch_add(1, Relaxed);
        }
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if ON.load(Relaxed) == 1 {
            CALLS.fetch_add(1, Relaxed);
        }
        System.realloc(p, l, n)
    }
}
#[global_allocator]
static A: Count = Count;

fn files() -> Vec<PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir("data/sec").unwrap().map(|x| x.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "htm")).collect();
    v.sort();
    v
}
fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) / 2.
}
fn time<T>(reps: usize, mut f: impl FnMut() -> T) -> f64 {
    med((0..reps).map(|_| { let t = Instant::now(); black_box(f()); t.elapsed().as_secs_f64() }).collect())
}
fn raw<T: Copy>(p: &str) -> Vec<T> {
    let b = std::fs::read(p).unwrap();
    let n = b.len() / size_of::<T>();
    let mut v = Vec::with_capacity(n);
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, n * size_of::<T>());
        v.set_len(n);
    }
    v
}
fn save<T: Copy>(p: &str, v: &[T]) {
    std::fs::write(p, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }).unwrap()
}
const DIR: &str = "bench/tmp/versus";

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize| a.get(i).map(|s| s.as_str()).unwrap_or("");
    match arg(1) {
        "text" => {
            // text <borrow|copy|full> <threads>; `count` as third word counts heap requests and sums the result
            let f: fn(&str) -> Page = if arg(2) == "copy" { visible_copying } else { visible };
            let full = arg(2) == "full";
            let th: usize = arg(3).parse()?;
            let docs: Vec<String> = files().iter().map(|p| std::fs::read_to_string(p).unwrap()).collect();
            let mb = docs.iter().map(|d| d.len()).sum::<usize>() as f64 / 1e6;
            let pool = rayon::ThreadPoolBuilder::new().num_threads(th).build()?;
            let run = || pool.install(|| docs.par_iter().with_max_len(1).map(|d| if full { let d = chunker::parse::parse(d); Page { chars: d.text.len(), ..Default::default() } } else { f(d) }).collect::<Vec<_>>());
            let s = time(5, run);
            ON.store(1, Relaxed);
            let r = run();
            ON.store(0, Relaxed);
            println!("{}", json!({"lang":"rust","how":arg(2),"threads":th,"mb":mb,"seconds":s,"mb_per_s":mb/s,"allocs":CALLS.load(Relaxed),
                "tags":r.iter().map(|x| x.tags).sum::<usize>(),"chars":r.iter().map(|x| x.chars).sum::<usize>(),"bold":r.iter().map(|x| x.bold).sum::<usize>(),"text_len":r.iter().map(|x| x.text.chars().count()).sum::<usize>()}));
            if arg(4) == "write" {
                std::fs::write(format!("{DIR}/rust_text.txt"), r.iter().map(|x| x.text.as_str()).collect::<Vec<_>>().join("\n=====\n"))?;
            }
        }
        "dot" => {
            let f = VecFile::<f32>::open(Path::new("data/wiki/base.vec"))?;
            let q = VecFile::<f32>::open(Path::new("data/wiki/queries.vec"))?.row(0).to_vec();
            let n = 1000;
            let v = f.all()[..n * 384].to_vec();
            let i8s: Vec<i8> = v.iter().map(|x| (x * 363.).round().clamp(-127., 127.) as i8).collect();
            let q8: Vec<i8> = q.iter().map(|x| (x * 363.).round().clamp(-127., 127.) as i8).collect();
            let bits: Vec<u64> = v.chunks(384).flat_map(binarize).collect();
            let qb = binarize(&q);
            let ns = |s: f64| s * 1e9 / n as f64;
            let o = json!({"lang":"rust",
              "f32_simple":ns(time(201, || v.chunks(384).map(|x| dot_f32_scalar(black_box(&q), x)).sum::<f32>())),
              "f32_simd":ns(time(201, || v.chunks(384).map(|x| dot_f32(black_box(&q), x)).sum::<f32>())),
              "i8":ns(time(201, || i8s.chunks(384).map(|x| dot_i8(black_box(&q8), x) as i64).sum::<i64>())),
              "bits":ns(time(201, || bits.chunks(6).map(|x| hamming(black_box(&qb), x) as u64).sum::<u64>())),
              "check":dot_f32(&q, &v[..384])});
            println!("{o}");
        }
        "scan" => {
            // one question against a million vectors
            let th: usize = arg(2).parse()?;
            let f = VecFile::<f32>::open(Path::new("data/wiki/base.vec"))?;
            let q = VecFile::<f32>::open(Path::new("data/wiki/queries.vec"))?.row(0).to_vec();
            let v = f.all().to_vec();
            let v8: Vec<i8> = raw(&format!("{DIR}/vec.i8"));
            let mut q8 = vec![0; 384];
            quantize_i8(&q, 363., &mut q8);
            rayon::ThreadPoolBuilder::new().num_threads(th).build_global()?;
            let fs = time(21, || v.par_chunks(384).with_min_len(4096).map(|x| dot_f32(&q, x)).collect::<Vec<_>>());
            let is = time(21, || v8.par_chunks(384).with_min_len(4096).map(|x| dot_i8(&q8, x)).collect::<Vec<_>>());
            println!("{}", json!({"lang":"rust","threads":th,"f32_ms":fs*1e3,"i8_ms":is*1e3}));
        }
        "export" => {
            std::fs::create_dir_all(DIR)?;
            let f = VecFile::<f32>::open(Path::new("data/wiki/base.vec"))?;
            let qf = VecFile::<f32>::open(Path::new("data/wiki/queries.vec"))?;
            let n: usize = 1_000_000;
            let base = &f.all()[..n * 384];
            let t = Instant::now();
            let ix = aclsearch::index::Index::build(base, 384, 16, 120);
            println!("build {:.1}s", t.elapsed().as_secs_f64());
            save(&format!("{DIR}/vec.i8"), &(0..n as u32).into_par_iter().flat_map_iter(|i| ix.node_query(i)).collect::<Vec<i8>>());
            save(&format!("{DIR}/graph.u32"), &(0..n as u32).into_par_iter().flat_map_iter(|i| { let mut v = ix.neighbors(i); v.resize(32, NONE); v }).collect::<Vec<u32>>());
            let acl = aclsearch::world::acl(base, 384, 0.0, 5);
            let (o, al, d_o, d) = acl.parts();
            save(&format!("{DIR}/off.u32"), o);
            save(&format!("{DIR}/allow.u16"), al);
            save(&format!("{DIR}/deny_off.u32"), d_o);
            save(&format!("{DIR}/deny.u16"), d);
            let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(3);
            let mut w = vec![];
            for s in [1.0, 0.3, 0.1, 0.03] {
                for i in 0..100 {
                    let u = aclsearch::world::user(&acl, s, &mut r);
                    let g: Vec<u16> = (0..1000).filter(|g| aclsearch::acl::has(&u, *g)).collect();
                    let q = aclsearch::index::Index::query(qf.row(i));
                    let e = ix.explain(&q.q, None, 1).down.last().unwrap().1;
                    let want: Vec<u32> = ix.search(&q, &u, &acl, 10, 100, aclsearch::index::Plan::InFilter).iter().map(|x| x.1).collect();
                    let mut c = 0;
                    acl.for_readable(&u, |_| c += 1);
                    w.push(json!({"share":s,"readable":c,"query":i,"groups":g,"q":q.q,"entry":e,"top":want}));
                }
            }
            std::fs::write(format!("{DIR}/work.json"), serde_json::to_string(&w)?)?;
        }
        "walk" => {
            let th: usize = arg(2).parse()?;
            let rd = |x: &str| format!("{DIR}/{x}");
            let (v, nb, off, allow, d_o, deny) = (raw::<i8>(&rd("vec.i8")), raw::<u32>(&rd("graph.u32")), raw::<u32>(&rd("off.u32")), raw::<u16>(&rd("allow.u16")), raw::<u32>(&rd("deny_off.u32")), raw::<u16>(&rd("deny.u16")));
            let g = Graph { dim: 384, slots: 32, vec: &v, nb: &nb, off: &off, allow: &allow, deny_off: &d_o, deny: &deny };
            let w: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(rd("work.json"))?)?;
            struct W { s: f64, q: Vec<i8>, e: u32, u: [u64; 16], top: Vec<u32> }
            let w: Vec<W> = w.iter().map(|x| W { s: x["share"].as_f64().unwrap(), q: serde_json::from_value(x["q"].clone()).unwrap(), e: x["entry"].as_u64().unwrap() as u32,
                u: groups(&serde_json::from_value::<Vec<u16>>(x["groups"].clone()).unwrap()), top: serde_json::from_value(x["top"].clone()).unwrap() }).collect();
            for s in [1.0, 0.3, 0.1, 0.03] {
                let (mut ms, mut again, mut cs, mut same) = (vec![], vec![], vec![], 0);
                let mut seen = vec![];
                for x in w.iter().filter(|x| x.s == s) {
                    let t = Instant::now();
                    let r = g.walk(&x.q, x.e, 100, &mut seen, |d| g.can_read(&x.u, d));
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                    // the same question again: now everything it touches is in the cache
                    let t = Instant::now();
                    black_box(g.walk(&x.q, x.e, 100, &mut seen, |d| g.can_read(&x.u, d)));
                    again.push(t.elapsed().as_secs_f64() * 1e3);
                    cs.push(r.1 as f64);
                    same += (r.0.iter().take(10).map(|z| z.1).collect::<Vec<_>>() == x.top) as usize;
                }
                println!("{}", json!({"lang":"rust","share":s,"ms":med(ms),"again_ms":med(again),"compared":med(cs),"same":same}));
            }
            let pool = rayon::ThreadPoolBuilder::new().num_threads(th).build()?;
            let big: Vec<&W> = (0..20).flat_map(|_| w.iter().filter(|x| x.s == 0.1)).collect();
            let t = Instant::now();
            pool.install(|| big.par_iter().for_each_init(Vec::new, |seen, x| { black_box(g.walk(&x.q, x.e, 100, seen, |d| g.can_read(&x.u, d))); }));
            println!("{}", json!({"lang":"rust","threads":th,"share":0.1,"per_s":big.len() as f64 / t.elapsed().as_secs_f64()}));
        }
        "acl" => {
            // permission lists of a million documents in two layouts
            let (off, allow) = (raw::<u32>(&format!("{DIR}/off.u32")), raw::<u16>(&format!("{DIR}/allow.u16")));
            let base = ragcore::mem::peak_rss_mb();
            let u = groups(&(0..50).collect::<Vec<u16>>());
            let has = |g: &u16| u[*g as usize / 64] >> (g % 64) & 1 == 1;
            let t = Instant::now();
            if arg(2) == "nested" {
                let v: Vec<Vec<u16>> = off.windows(2).map(|w| allow[w[0] as usize..w[1] as usize].to_vec()).collect();
                let b = t.elapsed().as_secs_f64();
                let m = peak_rss_mb() - base;
                let c = v.iter().filter(|x| x.iter().any(has)).count();
                let s = time(21, || v.iter().filter(|x| x.iter().any(has)).count());
                let t = Instant::now();
                drop(v);
                println!("{}", json!({"lang":"rust","layout":"nested","mb":m,"build_ms":b*1e3,"check_ms":s*1e3,"drop_ms":t.elapsed().as_secs_f64()*1e3,"hits":c}));
            } else {
                let f = || off.windows(2).filter(|w| allow[w[0] as usize..w[1] as usize].iter().any(has)).count();
                let c = f();
                let s = time(21, f);
                println!("{}", json!({"lang":"rust","layout":"flat","mb":(off.len()*4+allow.len()*2) as f64/1e6,"check_ms":s*1e3,"hits":c}));
            }
        }
        "titles" => {
            let t = Instant::now();
            let s = std::fs::read_to_string("data/wiki/titles.jsonl")?;
            let n;
            if arg(2) == "own" {
                let v: Vec<(String, String)> = s.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
                n = v.len();
                black_box(&v);
                println!("{}", json!({"lang":"rust","how":"own","seconds":t.elapsed().as_secs_f64(),"rss_mb":peak_rss_mb(),"n":n}));
            } else {
                // borrow when the text has no escapes, copy only when it must change
                let v: Vec<(std::borrow::Cow<str>, std::borrow::Cow<str>)> = s.lines().map(|l| borrow(l).unwrap_or_else(|| { let (a, b): (String, String) = serde_json::from_str(l).unwrap(); (a.into(), b.into()) })).collect();
                n = v.len();
                let c = v.iter().filter(|x| matches!(x.0, std::borrow::Cow::Borrowed(_))).count();
                println!("{}", json!({"lang":"rust","how":"borrow","seconds":t.elapsed().as_secs_f64(),"rss_mb":peak_rss_mb(),"n":n,"borrowed":c}));
            }
        }
        _ => anyhow::bail!("text | dot | scan | export | walk | acl | titles"),
    }
    Ok(())
}
fn borrow(l: &str) -> Option<(std::borrow::Cow<'_, str>, std::borrow::Cow<'_, str>)> {
    if l.contains('\\') {
        return None;
    }
    let (a, b) = l.strip_prefix("[\"")?.strip_suffix("\"]")?.split_once("\", \"")?;
    Some((a.into(), b.into()))
}
