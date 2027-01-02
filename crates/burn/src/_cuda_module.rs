//! Load our NVRTC kernels on the owning CUDA context. Keep PTX for devices
//! newer than the compiler. A driver can reject the PTX *version* while
//! accepting the same program assembled for this device by NVRTC.

use crate::Error;
use cudarc::{
    driver::{CudaFunction, CudaModule, CudaStream, DriverError, sys::CUresult},
    nvrtc::{self, Ptx, result, sys},
};
use std::{
    ffi::CString,
    fmt::Debug,
    io::Write,
    sync::{Arc, Mutex, MutexGuard},
};

fn failure(label: &str, stage: &'static str, detail: impl Debug) -> Error {
    // Error::Cuda stays Copy. Preserve the compiler log and CUDA status on
    // the diagnostic stream without making stderr failures fatal.
    let _ = writeln!(std::io::stderr(), "{label}: {stage}: {detail:?}");
    Error::Cuda(stage)
}

// These four source generators are self-contained, with fixed options and
// no includes or time macros. Keep at most one successful host image per
// generator. Never retain a module, stream or CUDA context in this cache.
pub(crate) struct Source {
    label: &'static str,
    latest: Mutex<Option<Arc<Image>>>,
}

struct Image {
    capability: (i32, i32),
    source: Box<str>,
    code: Ptx,
    native: bool,
}

impl Source {
    pub(crate) const fn new(label: &'static str) -> Self {
        Self {
            label,
            latest: Mutex::new(None),
        }
    }

    fn latest(&self) -> MutexGuard<'_, Option<Arc<Image>>> {
        self.latest.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lookup(&self, capability: (i32, i32), source: &str) -> Option<Arc<Image>> {
        self.latest()
            .as_ref()
            .filter(|image| image.capability == capability && &*image.source == source)
            .cloned()
    }

    fn module(&self, stream: &CudaStream, source: &str) -> Result<Arc<CudaModule>, Error> {
        let label = self.label;
        let context = stream.context();
        let capability = context
            .compute_capability()
            .map_err(|e| failure(label, "querying device capability", e.0))?;
        // Drop the lock before calling NVRTC or CUDA. Simultaneous cold
        // callers may compile twice but each loads on its own context.
        let cached = self.lookup(capability, source);
        let load_binary = |code| {
            context
                .load_module(code)
                .map_err(|e| failure(label, "loading CUBIN", (capability, e.0)))
        };
        let (ptx, fresh) = match cached {
            Some(image) if image.native => return load_binary(image.code.clone()),
            Some(image) => (image.code.clone(), None),
            None => {
                // SAFETY: NVRTC comes from the same trusted installation as the driver.
                if !unsafe { sys::is_culib_present() } {
                    return Err(Error::Cuda("loading NVRTC"));
                }
                let code =
                    nvrtc::compile_ptx(source).map_err(|e| failure(label, "compiling PTX", e))?;
                (code.clone(), Some((code, false)))
            }
        };
        let (module, compiled) = load(label, context.load_module(ptx).map(|m| (m, fresh)), || {
            let arch = format!("sm_{}{}", capability.0, capability.1);
            let code = cubin(label, source, &arch)?;
            let module = load_binary(code.clone())?;
            Ok((module, Some((code, true))))
        })?;
        if let Some((code, native)) = compiled {
            *self.latest() = Some(Arc::new(Image {
                capability,
                source: source.into(),
                code,
                native,
            }));
        }
        Ok(module)
    }

    pub(crate) fn kernels(
        &self,
        stream: &CudaStream,
        source: &str,
    ) -> Result<impl Fn(&str) -> Result<CudaFunction, Error> + use<>, Error> {
        let module = self.module(stream, source)?;
        let label = self.label;
        Ok(move |name: &str| {
            module
                .load_function(name)
                .map_err(|e| failure(label, "resolving a kernel", (name, e.0)))
        })
    }
}

fn load<T>(
    label: &str,
    ptx: Result<T, DriverError>,
    native: impl FnOnce() -> Result<T, Error>,
) -> Result<T, Error> {
    match ptx {
        Ok(module) => Ok(module),
        Err(DriverError(CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION)) => {
            let _ = writeln!(
                std::io::stderr(),
                "{label}: CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222), compiling native CUBIN"
            );
            native()
        }
        Err(e) => Err(failure(label, "loading PTX", e.0)),
    }
}

// cudarc 0.19's safe compiler returns only PTX. Keep program ownership
// local and pass the resulting bytes to its normal binary module loader.
fn cubin(label: &str, source: &str, arch: &str) -> Result<Ptx, Error> {
    struct Program(sys::nvrtcProgram);
    impl Drop for Program {
        fn drop(&mut self) {
            // SAFETY: This guard owns the only program handle.
            let _ = unsafe { result::destroy_program(self.0) };
        }
    }

    let source = CString::new(source).map_err(|e| failure(label, "preparing CUDA source", e))?;
    let program = Program(
        result::create_program(&source, None)
            .map_err(|e| failure(label, "creating the CUBIN program", e))?,
    );
    let options = [format!("--gpu-architecture={arch}")];
    // SAFETY: The guard outlives all calls below and drops before the source.
    if let Err(status) = unsafe { result::compile_program(program.0, &options) } {
        // SAFETY: Query only this live program, immediately after compilation.
        let log = unsafe { result::get_program_log(program.0) }.map(|chars| {
            let bytes: Vec<_> = chars
                .into_iter()
                .take_while(|&c| c != 0)
                .map(|c| u8::from_ne_bytes(c.to_ne_bytes()))
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        });
        return Err(failure(label, "compiling CUBIN", (arch, status, log)));
    }
    let mut len = 0;
    // SAFETY: Compilation succeeded and len names writable storage.
    unsafe { sys::nvrtcGetCUBINSize(program.0, &mut len) }
        .result()
        .map_err(|e| failure(label, "querying CUBIN size", (arch, e)))?;
    if len == 0 {
        return Err(failure(label, "obtaining a nonempty CUBIN", arch));
    }
    let mut bytes = vec![0u8; len];
    // SAFETY: This buffer has exactly the size just reported for the unchanged program.
    unsafe { sys::nvrtcGetCUBIN(program.0, bytes.as_mut_ptr().cast()) }
        .result()
        .map_err(|e| failure(label, "reading CUBIN", (arch, e)))?;
    Ok(Ptx::from_binary(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_host_image_is_scoped_to_the_exact_source_and_target() {
        fn image(arch: (i32, i32), source: &str) -> Arc<Image> {
            Arc::new(Image {
                capability: arch,
                source: source.into(),
                code: Ptx::from_binary(vec![1]),
                native: true,
            })
        }
        let cache = Source::new("test");
        assert!(cache.lookup((8, 6), "f").is_none());
        let first = image((8, 6), "f");
        *cache.latest() = Some(first.clone());
        assert!(Arc::ptr_eq(&first, &cache.lookup((8, 6), "f").unwrap()));
        assert!(cache.lookup((8, 6), "g").is_none());
        assert!(cache.lookup((8, 0), "f").is_none());
        *cache.latest() = Some(image((8, 6), "g"));
        assert!(cache.lookup((8, 6), "f").is_none());
        assert_eq!(Arc::strong_count(&first), 1);
    }

    #[test]
    fn only_an_unsupported_ptx_version_retries_native_compilation() {
        let native = || Ok(2);
        assert_eq!(load("test", Ok(1), native), Ok(1));
        let unsupported = Err(DriverError(CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION));
        assert_eq!(load("test", unsupported, native), Ok(2));
        let failed = Error::Cuda("compiling CUBIN");
        assert_eq!(load("test", unsupported, || Err(failed)), Err(failed));
        for status in [
            CUresult::CUDA_ERROR_INVALID_PTX,
            CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU,
            CUresult::CUDA_ERROR_OUT_OF_MEMORY,
        ] {
            assert_eq!(
                load("test", Err(DriverError(status)), native),
                Err(Error::Cuda("loading PTX"))
            );
        }
    }
}
