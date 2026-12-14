//! Two of our Rust functions, offered to Python.
use numpy::PyReadonlyArray1;
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use versus::{text, walk};

/// Does nothing. Used to measure the price of one call.
#[pyfunction]
fn nothing(x: i64) -> i64 {
    x
}
/// Visible text of one page. Other Python threads may run meanwhile.
#[pyfunction]
fn visible(py: Python<'_>, html: &str) -> (String, usize) {
    let p = py.detach(|| text::visible(html));
    (p.text, p.chars)
}
/// Visible text of many pages, on all cores.
#[pyfunction]
fn visible_many(py: Python<'_>, pages: Vec<String>) -> Vec<String> {
    py.detach(|| pages.par_iter().with_max_len(1).map(|p| text::visible(p).text).collect())
}
#[pyclass(frozen)]
struct Searcher {
    vec: Vec<i8>,
    nb: Vec<u32>,
    off: Vec<u32>,
    allow: Vec<u16>,
    deny_off: Vec<u32>,
    deny: Vec<u16>,
}
#[pymethods]
impl Searcher {
    #[new]
    fn new(vec: PyReadonlyArray1<i8>, nb: PyReadonlyArray1<u32>, off: PyReadonlyArray1<u32>, allow: PyReadonlyArray1<u16>, deny_off: PyReadonlyArray1<u32>, deny: PyReadonlyArray1<u16>) -> PyResult<Self> {
        Ok(Self { vec: vec.as_slice()?.to_vec(), nb: nb.as_slice()?.to_vec(), off: off.as_slice()?.to_vec(), allow: allow.as_slice()?.to_vec(), deny_off: deny_off.as_slice()?.to_vec(), deny: deny.as_slice()?.to_vec() })
    }
    fn search(&self, py: Python<'_>, q: PyReadonlyArray1<i8>, entry: u32, groups: Vec<u16>, k: usize) -> PyResult<Vec<(i32, u32)>> {
        let q = q.as_slice()?;
        if q.len() != 384 || groups.iter().any(|g| *g >= 1024) {
            return Err(PyValueError::new_err("bad question or group"));
        }
        let g = walk::Graph { dim: 384, slots: 32, vec: &self.vec, nb: &self.nb, off: &self.off, allow: &self.allow, deny_off: &self.deny_off, deny: &self.deny };
        let u = walk::groups(&groups);
        let mut r = py.detach(|| g.walk(q, entry, 100, &mut vec![], |d| g.can_read(&u, d)).0);
        r.truncate(k);
        Ok(r)
    }
}
#[pymodule]
fn pyfast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nothing, m)?)?;
    m.add_function(wrap_pyfunction!(visible, m)?)?;
    m.add_function(wrap_pyfunction!(visible_many, m)?)?;
    m.add_class::<Searcher>()
}
