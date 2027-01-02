use compact_probe::root::BoundedReturns;
use std::hint::black_box;
use std::io::{self, BufRead};
use std::time::Instant;

#[cfg(meter)]
mod meter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static N: AtomicUsize = AtomicUsize::new(0);
    static BYTES: AtomicUsize = AtomicUsize::new(0);
    struct Meter;
    #[global_allocator]
    static A: Meter = Meter;
    // SAFETY: Forward all arguments to System and count requested bytes without allocation.
    unsafe impl GlobalAlloc for Meter {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            N.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size(), Relaxed);
            unsafe { System.alloc(layout) }
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            N.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size(), Relaxed);
            unsafe { System.alloc_zeroed(layout) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            unsafe { System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            N.fetch_add(1, Relaxed);
            BYTES.fetch_add(n, Relaxed);
            unsafe { System.realloc(p, l, n) }
        }
    }
    pub fn read() -> (usize, usize) {
        (N.load(Relaxed), BYTES.load(Relaxed))
    }
}
type Pair = (f64, f64);
struct Panel {
    task: Pair,
    limits: Vec<Pair>,
    samples: Vec<Pair>,
}
fn parse(input: &str) -> Vec<Panel> {
    let mut panels = Vec::new();
    for line in input.lines().skip(1) {
        let row: Vec<_> = line.split(',').collect();
        let v = |i: usize| row[i].parse::<f64>().unwrap();
        let id = row[5].parse::<usize>().unwrap();
        if id == 0 {
            panels.push(Panel {
                task: (v(14), v(15)),
                limits: Vec::new(),
                samples: Vec::new(),
            });
        }
        let p = panels.last_mut().unwrap();
        assert_eq!(p.task, (v(14), v(15)));
        assert_eq!(id, p.samples.len());
        p.limits.push((v(16), v(17)));
        p.samples.push((v(6), v(9)));
    }
    assert_eq!(panels.len(), 51);
    assert!(panels.iter().all(|p| p.samples.len() == 32));
    panels
}

#[inline(never)]
fn execute(panels: &[Panel], ordered: bool) -> u64 {
    let mut digest = 0u64;
    for panel in panels {
        let mut rows = std::array::from_fn::<_, 2, _>(|_| {
            if ordered {
                BoundedReturns::from_bounds(&panel.limits).unwrap()
            } else {
                BoundedReturns::uniform(panel.samples.len() as u64, panel.task).unwrap()
            }
        });
        for &(a, b) in &panel.samples {
            rows[0].observe(a).unwrap();
            rows[1].observe(b).unwrap();
            let pick = BoundedReturns::settled_slot(&rows);
            digest = digest.rotate_left(11) ^ pick.unwrap_or(2) as u64;
            for row in &rows {
                let (l, h) = row.mean_bounds();
                digest = digest.rotate_left(23) ^ l.to_bits();
                digest = digest.rotate_left(13) ^ h.to_bits();
            }
        }
    }
    digest
}

fn main() {
    let panels = parse(&std::fs::read_to_string("records.csv").unwrap());
    println!("size {}", size_of::<BoundedReturns>());
    for ordered in [false, true] {
        #[cfg(meter)]
        let (n, b) = meter::read();
        let hash = execute(&panels, ordered);
        #[cfg(meter)]
        {
            let (m, c) = meter::read();
            println!("alloc {ordered} {} {}", m - n, c - b);
        }
        println!("value {ordered} {hash:016x}");
    }
    for line in io::stdin().lock().lines() {
        let ordered = line.unwrap().parse::<bool>().unwrap();
        for _ in 0..2 {
            black_box(execute(&panels, ordered));
        }
        let mut times = [0; 31];
        for t in &mut times {
            let start = Instant::now();
            black_box(execute(black_box(&panels), black_box(ordered)));
            *t = start.elapsed().as_nanos();
        }
        println!("{times:?}");
    }
}
