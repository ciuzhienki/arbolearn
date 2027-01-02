//! Peak and current process memory for paired benchmark workers on Linux.

fn mib(text: &str, key: &str) -> Option<f64> {
    let row = text.lines().find_map(|line| line.strip_prefix(key))?;
    let mut fields = row.split_ascii_whitespace();
    let kib = fields.next()?.parse::<u64>().ok()?;
    (fields.next()? == "kB" && fields.next().is_none()).then_some(kib as f64 / 1024.)
}

// Same counters as the controller. Read the peak before walking page tables and only send the four numeric fields.
pub(super) fn memory() -> serde_json::Value {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let pages = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    serde_json::json!({
        "peak_mib": mib(&status, "VmHWM:"),
        "resident_mib": mib(&pages, "Rss:"),
        "anonymous_mib": mib(&pages, "Anonymous:"),
        "anon_huge_mib": mib(&pages, "AnonHugePages:"),
    })
}

#[test]
fn peak_and_page_samples_keep_distinct_units_and_missing_values() {
    let status = "VmRSS:\t4096 kB\nVmHWM: 6144 kB\n";
    assert_eq!(mib(status, "VmHWM:"), Some(6.));
    assert_eq!(mib(status, "Rss:"), None);
    assert_eq!(mib("Rss: 13 kB\n", "Rss:"), Some(13. / 1024.));
    assert_eq!(mib("Rss: 0 kB", "Rss:"), Some(0.));
    for invalid in ["", "Rss: 1", "Rss: -4 kB", "Rss: 1 MB", "Rss: 1 kB 2"] {
        assert_eq!(mib(invalid, "Rss:"), None);
    }
}
