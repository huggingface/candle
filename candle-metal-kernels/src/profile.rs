use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

fn enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("CANDLE_METAL_PROFILE").is_ok())
}
fn names() -> &'static Mutex<HashMap<usize, String>> {
    static M: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(HashMap::new()))
}
fn current() -> &'static Mutex<Vec<String>> {
    static M: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(Vec::new()))
}
fn stats() -> &'static Mutex<HashMap<String, (usize, f64)>> {
    static M: OnceLock<Mutex<HashMap<String, (usize, f64)>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(HashMap::new()))
}
pub fn record_pipeline(ptr: usize, name: &str) {
    if enabled() { names().lock().unwrap().insert(ptr, name.to_string()); }
}
pub fn note_use(ptr: usize) {
    if enabled() {
        let n = names().lock().unwrap().get(&ptr).cloned().unwrap_or_else(|| "?".to_string());
        let mut c = current().lock().unwrap();
        if c.last() != Some(&n) { c.push(n); }
    }
}
pub fn note_name(n: &str) {
    if enabled() { current().lock().unwrap().push(n.to_string()); }
}
pub fn on_commit(cb: &crate::metal::CommandBuffer) {
    if !enabled() { return; }
    cb.wait_until_completed();
    let t = cb.gpu_seconds();
    let key = std::mem::take(&mut *current().lock().unwrap()).join("+");
    let mut s = stats().lock().unwrap();
    let e = s.entry(key).or_insert((0, 0.0));
    e.0 += 1; e.1 += t;
}
pub fn reset() { stats().lock().unwrap().clear(); }
pub fn dump() -> String {
    let s = stats().lock().unwrap();
    let total: f64 = s.values().map(|v| v.1).sum();
    let mut v: Vec<_> = s.iter().collect();
    v.sort_by(|a, b| b.1 .1.partial_cmp(&a.1 .1).unwrap());
    let mut out = format!("TOTAL gpu {:.1} ms\n", total * 1e3);
    for (k, (n, t)) in v.iter().take(40) {
        out.push_str(&format!("{:9.2} ms {:5.1}% n={:6} {}\n", t * 1e3, 100.0 * t / total, n, k));
    }
    out
}
