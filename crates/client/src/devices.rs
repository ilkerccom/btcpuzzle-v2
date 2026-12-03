//! One numbered list of GPUs across backends.
//!
//! With `backend=auto`, NVIDIA cards come first through CUDA (in CUDA order,
//! the same numbering v1 used), followed by the other OpenCL GPUs. If CUDA is
//! unavailable, NVIDIA cards are listed through OpenCL instead.

use crate::cuda;
use crate::engine::Searcher;
use crate::log;
use crate::opencl;

#[derive(Clone)]
pub enum Kind {
    Cuda(cuda::DeviceInfo),
    OpenCl(opencl::DeviceInfo),
}

#[derive(Clone)]
pub struct Entry {
    pub index: usize,
    pub kind: Kind,
}

impl Entry {
    pub fn name(&self) -> &str {
        match &self.kind {
            Kind::Cuda(d) => &d.name,
            Kind::OpenCl(d) => &d.name,
        }
    }

    pub fn integrated(&self) -> bool {
        match &self.kind {
            Kind::Cuda(d) => d.integrated,
            Kind::OpenCl(d) => d.integrated,
        }
    }

    pub fn backend(&self) -> &'static str {
        match self.kind {
            Kind::Cuda(_) => "cuda",
            Kind::OpenCl(_) => "opencl",
        }
    }

    pub fn describe(&self) -> String {
        match &self.kind {
            Kind::Cuda(d) => format!(
                "{} SMs, {} MHz, {} MB, compute {}.{}",
                d.multiprocessors,
                d.clock_mhz,
                d.memory_mb,
                d.compute_capability.0,
                d.compute_capability.1
            ),
            Kind::OpenCl(d) => format!(
                "{}, {} compute units, {} MHz, {} MB",
                d.vendor, d.compute_units, d.clock_mhz, d.memory_mb
            ),
        }
    }
}

/// GPUs for `backend` ("auto", "cuda" or "opencl"), numbered from 0.
pub fn list(backend: &str) -> Vec<Entry> {
    let mut kinds = Vec::new();
    let cuda_devs = if backend == "opencl" {
        Vec::new()
    } else {
        cuda::list_devices()
    };
    let have_cuda = !cuda_devs.is_empty();
    kinds.extend(cuda_devs.into_iter().map(Kind::Cuda));
    if backend != "cuda" {
        for d in opencl::list_devices() {
            // NVIDIA cards already appear through CUDA.
            if backend == "auto" && have_cuda && d.is_nvidia() {
                continue;
            }
            kinds.push(Kind::OpenCl(d));
        }
    }
    kinds
        .into_iter()
        .enumerate()
        .map(|(index, kind)| Entry { index, kind })
        .collect()
}

/// The same NVIDIA card through OpenCL: matched by PCI bus and device number,
/// or by name when the driver reports no PCI location and the name is unique.
pub fn opencl_twin(d: &cuda::DeviceInfo) -> Option<opencl::DeviceInfo> {
    let nv: Vec<opencl::DeviceInfo> = opencl::list_devices()
        .into_iter()
        .filter(|o| o.is_nvidia())
        .collect();
    if let Some(o) = nv.iter().find(|o| o.pci_nv == Some((d.pci.1, d.pci.2))) {
        return Some(o.clone());
    }
    let same: Vec<&opencl::DeviceInfo> = nv
        .iter()
        .filter(|o| o.pci_nv.is_none() && o.name == d.name)
        .collect();
    if same.len() == 1 {
        Some(same[0].clone())
    } else {
        None
    }
}

/// Opens a device. A CUDA device that fails to open falls back to the same
/// card through OpenCL (for example when the driver is too old for the kernel).
pub fn open(e: &Entry) -> Result<Box<dyn Searcher>, String> {
    match &e.kind {
        Kind::OpenCl(d) => Ok(Box::new(opencl::OclSearcher::new(d)?)),
        Kind::Cuda(d) => match cuda::CudaSearcher::new(d) {
            Ok(s) => Ok(Box::new(s)),
            Err(cuda_err) => match opencl_twin(d) {
                Some(o) => {
                    log::warn(&format!(
                        "{}: {cuda_err}; using OpenCL for this card instead.",
                        d.name
                    ));
                    Ok(Box::new(opencl::OclSearcher::new(&o)?))
                }
                None => Err(cuda_err),
            },
        },
    }
}
