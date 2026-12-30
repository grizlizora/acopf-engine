use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    if env::var("CARGO_FEATURE_ACCELERATE_BLAS").is_ok() {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
    if env::var("CARGO_FEATURE_OPENBLAS").is_ok() {
        println!("cargo:rustc-link-lib=openblas");
    }
    println!("cargo:rerun-if-changed=../../gpu/src/acopf_gpu_backend.cpp");
    println!("cargo:rerun-if-changed=../../gpu/include/acopf_gpu.h");
    if env::var("CARGO_FEATURE_CPP_GPU").is_err() {
        return;
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("MANIFEST_DIR"));
    let gpu_dir = manifest_dir.join("../../gpu");
    let obj = out_dir.join("acopf_gpu_backend.o");
    let lib = out_dir.join("libacopf_gpu.a");

    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".to_string());
    let status = Command::new(&cxx)
        .args(["-std=c++17", "-O3", "-fPIC", "-c"])
        .arg(format!("-I{}", gpu_dir.join("include").display()))
        .arg(gpu_dir.join("src/acopf_gpu_backend.cpp"))
        .arg("-o").arg(&obj)
        .status()
        .expect("failed to invoke C++ compiler for cpp-gpu feature");
    assert!(status.success(), "C++ compilation of acopf_gpu_backend.cpp failed");

    let ar_st = Command::new("ar").args(["crs"]).arg(&lib).arg(&obj).status().expect("ar failed");
    assert!(ar_st.success(), "ar archive failed");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=acopf_gpu");
}
