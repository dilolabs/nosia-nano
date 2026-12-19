use std::{env, path::PathBuf, process::Command};

#[cfg(all(feature = "paged-context", feature = "long-context"))]
compile_error!("select only one context profile");

fn main() {
    let cuda =
        PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda-13.0".into()));
    let build = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=cuda/engine.cu");
    println!("cargo:rerun-if-changed=cuda/graph.cuh");
    println!("cargo:rerun-if-changed=cuda/vision.cuh");
    println!("cargo:rerun-if-changed=cuda/ops.cuh");
    println!("cargo:rerun-if-changed=cuda/kv.cuh");
    println!("cargo:rerun-if-changed=cuda/pages.cuh");
    println!("cargo:rerun-if-changed=cuda/prefill.cuh");
    println!("cargo:rerun-if-changed=cuda/fp4.cuh");
    println!("cargo:rerun-if-changed=cuda/q8.cuh");
    println!("cargo:rerun-if-changed=cuda/fused_q8.cuh");
    println!("cargo:rerun-if-changed=cuda/low.cuh");
    println!("cargo:rerun-if-changed=cuda/shared_int4.cuh");
    println!("cargo:rerun-if-changed=cuda/head.cuh");
    println!("cargo:rerun-if-changed=cuda/head_projection.cuh");
    println!("cargo:rerun-if-changed=cuda/decode_heads.cuh");
    println!("cargo:rerun-if-changed=cuda/mixer_decode.cuh");
    println!("cargo:rerun-if-changed=cuda/sampling.cuh");
    println!("cargo:rerun-if-changed=cuda/filter.cuh");
    println!("cargo:rerun-if-changed=cuda/advanced.cuh");
    println!("cargo:rerun-if-changed=cuda/mtp.cuh");
    println!("cargo:rerun-if-changed=cuda/suffix.cuh");
    println!("cargo:rerun-if-changed=cuda/sparse_draft.cuh");
    println!("cargo:rerun-if-changed=cuda/long.cuh");
    println!("cargo:rerun-if-changed=cuda/select.cuh");
    println!("cargo:rerun-if-changed=cuda/sparse.cuh");
    println!("cargo:rerun-if-changed=cuda/batched_bf16.cuh");
    println!("cargo:rerun-if-changed=cuda/routing.cuh");
    println!("cargo:rerun-if-changed=cuda/pack_lanes.cuh");
    println!("cargo:rerun-if-changed=cuda/route_tiles.cuh");
    println!("cargo:rerun-if-changed=cuda/gate_packing.cuh");
    println!("cargo:rerun-if-changed=cuda/latent.cuh");
    println!("cargo:rerun-if-changed=cuda/prefill_pv.cuh");
    println!("cargo:rerun-if-changed=cuda/prefill_qk.cuh");
    let mut nvcc = Command::new(cuda.join("bin/nvcc"));
    if cfg!(feature = "paged-context") {
        nvcc.arg("-DNANO_PAGED_CONTEXT");
        println!(
            "cargo:rustc-link-search=native={}/lib64/stubs",
            cuda.display()
        );
    } else if cfg!(feature = "long-context") {
        nvcc.arg("-DNANO_LONG_CONTEXT");
    }
    let status = nvcc
        .args([
            "-std=c++17",
            "-gencode=arch=compute_121a,code=sm_121a",
            "--default-stream=per-thread",
            "-O3",
            "-Xcompiler",
            "-fPIC",
            "--lib",
            "cuda/engine.cu",
            "-o",
        ])
        .arg(build.join("libnano.a"))
        .status()
        .expect("CUDA 13 nvcc required, set CUDA_HOME");
    assert!(status.success(), "CUDA build failed");
    println!("cargo:rustc-link-search=native={}", build.display());
    println!("cargo:rustc-link-search=native={}/lib64", cuda.display());
    println!("cargo:rustc-link-lib=static=nano");
    if cfg!(feature = "paged-context") {
        println!("cargo:rustc-link-lib=dylib=cuda");
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
