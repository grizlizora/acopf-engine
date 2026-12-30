use acopf_core::sha256::{hash_f64_slices, sha256_hex};
use std::process::Command;

#[test]
fn test_sha256_fips_180_4_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let h1 = hash_f64_slices(&[&[1.0, 2.5], &[-3.25]]);
    let h2 = hash_f64_slices(&[&[1.0, 2.5], &[-3.25]]);
    let h3 = hash_f64_slices(&[&[1.0, 2.500000000001], &[-3.25]]);
    assert_eq!(h1, h2);
    assert_ne!(h1, h3);
}

#[test]
fn test_prove_external_cli_smoke_case14() {
    let Some(pglib) = acopf_core::resolve_pglib_dir() else { return; };
    if !pglib.join("BASELINE.md").is_file() {
        return;
    }
    let tmp = std::env::temp_dir().join("acopf_test_prove_smoke.json");
    let dump = std::env::temp_dir().join("acopf_test_prove_dump");
    let _ = std::fs::remove_dir_all(&dump);
    let bin = env!("CARGO_BIN_EXE_acopf");
    let out = Command::new(bin)
        .args([
            "prove-external",
            "--pglib-dir", &pglib.to_string_lossy(),
            "--out", &tmp.to_string_lossy(),
            "--dump-solutions-dir", &dump.to_string_lossy(),
            "--max-cases", "1",
            "--check-determinism",
        ])
        .output()
        .expect("run acopf prove-external");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let txt = std::fs::read_to_string(&tmp).expect("read proof report");
    let v: serde_json::Value = serde_json::from_str(&txt).expect("valid json");
    assert_eq!(v["all_gates_passed"], true);
    assert_eq!(v["cpu_only"], true);
    assert_eq!(v["cases"].as_array().unwrap().len(), 1);
    assert_eq!(v["report_sha256"].as_str().unwrap().len(), 64);
    assert!(dump.join("pglib_opf_case14_ieee.json").is_file());
    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_dir_all(&dump);
}
