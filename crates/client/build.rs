//! Compiles the range kernel for CUDA into a fat binary (machine code for
//! common GPU generations plus PTX for newer ones) and embeds it.
//!
//! Without `nvcc` the client is built without the CUDA backend; NVIDIA cards
//! then run through OpenCL. Set BTCPUZZLE_NVCC to choose a specific nvcc,
//! or BTCPUZZLE_NO_CUDA=1 to skip CUDA.

use std::path::{Path, PathBuf};
use std::process::Command;

const KERNEL: &str = "src/kernels/kernels.cl";

fn main() {
    embed_windows_resources("btcpuzzle.info pool client");
    println!("cargo::rustc-check-cfg=cfg(has_cuda)");
    println!("cargo:rerun-if-changed={KERNEL}");
    for v in [
        "BTCPUZZLE_NVCC",
        "BTCPUZZLE_NVCC_FLAGS",
        "BTCPUZZLE_NO_CUDA",
        "CUDA_PATH",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    if std::env::var_os("BTCPUZZLE_NO_CUDA").is_some() {
        return;
    }
    let candidates = find_nvcc();
    if candidates.is_empty() {
        println!("cargo:warning=nvcc not found: building without the CUDA backend");
        return;
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("kernels.fatbin");
    let mut errors = Vec::new();
    for nvcc in &candidates {
        match compile(nvcc, &out) {
            Ok(()) => {
                println!("cargo:rustc-cfg=has_cuda");
                return;
            }
            Err(e) => errors.push(e),
        }
    }
    println!(
        "cargo:warning=CUDA kernel not built ({}); building without the CUDA backend",
        errors.join("; ")
    );
}

/// nvcc candidates, tried in order: BTCPUZZLE_NVCC alone if set; otherwise
/// CUDA 12 installs first (they still target Pascal/Volta, which CUDA 13
/// dropped), then CUDA_PATH, then PATH. A candidate that cannot work with the
/// installed host compiler is skipped.
fn find_nvcc() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = std::env::var_os("BTCPUZZLE_NVCC") {
        out.push(PathBuf::from(p));
        return out;
    }
    for p in nvcc_paths() {
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

fn nvcc_paths() -> Vec<PathBuf> {
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    let mut found = Vec::new();
    let mut v12: Vec<(String, PathBuf)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("CUDA_PATH_V12_"))
        .map(|(k, v)| (k, Path::new(&v).join("bin").join(exe)))
        .filter(|(_, p)| p.exists())
        .collect();
    v12.sort();
    found.extend(v12.into_iter().rev().map(|(_, p)| p));
    for root in ["/usr/local/cuda-12", "/usr/local/cuda"] {
        let p = Path::new(root).join("bin").join(exe);
        if p.exists() {
            found.push(p);
        }
    }
    if let Some(cp) = std::env::var_os("CUDA_PATH") {
        let p = Path::new(&cp).join("bin").join(exe);
        if p.exists() {
            found.push(p);
        }
    }
    if Command::new(exe)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        found.push(PathBuf::from(exe));
    }
    found
}

fn nvcc_version(nvcc: &Path) -> Option<(u32, u32)> {
    let out = Command::new(nvcc).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let rel = text.split("release ").nth(1)?;
    let ver = rel.split(',').next()?.trim();
    let mut it = ver.split('.');
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}

fn compile(nvcc: &Path, out: &Path) -> Result<(), String> {
    let (major, minor) = nvcc_version(nvcc).ok_or("cannot read the nvcc version")?;
    // Machine code for these generations, PTX of the newest for the future.
    let archs: Vec<u32> = if major >= 13 {
        vec![75, 80, 86, 89, 90, 100, 120]
    } else if major == 12 && minor >= 8 {
        vec![61, 70, 75, 80, 86, 89, 90, 120]
    } else {
        vec![61, 70, 75, 80, 86, 89, 90]
    };
    let mut cmd = Command::new(nvcc);
    cmd.args([
        "-fatbin",
        "-O3",
        "-x",
        "cu",
        "-Xptxas",
        "-O3",
        // Best measured balance of occupancy and spills on an RTX 3090.
        "-maxrregcount=128",
        "-diag-suppress",
        "177",
    ]);
    for a in &archs {
        cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }
    // Extra flags for experiments, e.g. BTCPUZZLE_NVCC_FLAGS="-maxrregcount=128".
    if let Ok(extra) = std::env::var("BTCPUZZLE_NVCC_FLAGS") {
        cmd.args(extra.split_whitespace());
    }
    let last = archs.last().unwrap();
    cmd.arg(format!("-gencode=arch=compute_{last},code=compute_{last}"));
    cmd.arg("-o").arg(out).arg(KERNEL);

    #[cfg(windows)]
    {
        // nvcc needs the MSVC host compiler; find it the way cc does.
        let target = std::env::var("TARGET").unwrap_or_else(|_| "x86_64-pc-windows-msvc".into());
        if let Some(tool) = cc::windows_registry::find_tool(&target, "cl.exe") {
            if let Some(dir) = tool.path().parent() {
                cmd.arg("-ccbin").arg(dir);
            }
            for (k, v) in tool.get_envs() {
                cmd.env(k, v);
            }
        }
        cmd.arg("-allow-unsupported-compiler");
    }

    let output = cmd
        .output()
        .map_err(|e| format!("cannot run {}: {e}", nvcc.display()))?;
    if !output.status.success() {
        let err = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stderr),
            String::from_utf8_lossy(&output.stdout)
        );
        let first: Vec<&str> = err
            .lines()
            .filter(|l| l.contains("error"))
            .take(3)
            .collect();
        return Err(format!(
            "nvcc {major}.{minor} failed: {}",
            first.join(" | ")
        ));
    }
    Ok(())
}

/// Windows: embeds assets/icon.ico (if present) and the version information
/// into the executable. Run scripts/make_icon.py to create the .ico.
fn embed_windows_resources(description: &str) {
    let ico = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/icon.ico");
    println!("cargo:rerun-if-changed={}", ico.display());
    #[cfg(windows)]
    {
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
            return;
        }
        let mut res = winresource::WindowsResource::new();
        if ico.exists() {
            res.set_icon(&ico.to_string_lossy());
        }
        res.set("ProductName", "btcpuzzle.info client");
        res.set("FileDescription", description);
        res.set("LegalCopyright", "GPL-3.0-or-later");
        if let Err(e) = res.compile() {
            println!("cargo:warning=Windows resources (icon) not embedded: {e}");
        }
    }
    #[cfg(not(windows))]
    let _ = description;
}
