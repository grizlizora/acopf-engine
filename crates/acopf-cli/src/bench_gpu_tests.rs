use crate::bench_gpu::run_bench_gpu_report;
use crate::sha256_lite::sha256_hex;
use acopf_gpu::parse_gpu_precision;

#[test]
fn test_gpu_precision_env_parsing() {
    assert_eq!(parse_gpu_precision(None), "auto");
    assert_eq!(parse_gpu_precision(Some("auto")), "auto");
    assert_eq!(parse_gpu_precision(Some("AUTO")), "auto");
    assert_eq!(parse_gpu_precision(Some("f64")), "f64");
    assert_eq!(parse_gpu_precision(Some(" F64 ")), "f64");
    assert_eq!(parse_gpu_precision(Some("df64")), "df64");
    assert_eq!(parse_gpu_precision(Some("DF64")), "df64");
    assert_eq!(parse_gpu_precision(Some("f32")), "df64");
    assert_eq!(parse_gpu_precision(Some("unknown")), "auto");
}

#[test]
fn test_bench_gpu_report_schema_and_sha256() {
    let mut rep = run_bench_gpu_report(1, true).expect("compact bench-gpu should succeed");
    assert!(rep.all_parity_passed, "all 6 GPU parity kernels must pass: {:?}", rep.parity);
    assert_eq!(rep.parity.len(), 6);
    let names: Vec<&str> = rep.parity.iter().map(|p| p.kernel.as_str()).collect();
    assert_eq!(names, vec!["dot", "spmv_sym_csc", "branch_batch", "n1_lodf", "n1_lodf_phi", "td_fbs"]);
    assert_eq!(rep.sweep.len(), 5);
    assert_eq!(rep.report_sha256.len(), 64);

    let saved_sha = std::mem::take(&mut rep.report_sha256);
    let canonical = serde_json::to_string(&rep).unwrap();
    assert_eq!(saved_sha, sha256_hex(canonical.as_bytes()));

    rep.report_sha256 = saved_sha;
    let v: serde_json::Value = serde_json::to_value(&rep).unwrap();
    assert!(v["adapter"]["precision_env"].is_string());
    assert!(v["adapter"]["available"].is_boolean());
    assert!(v["cold_init_ms"].is_f64());
    assert!(v["memory_hygiene"]["pool_allocs_delta"].is_u64());
    assert_eq!(v["zero_posthoc_offset"], true);
}
